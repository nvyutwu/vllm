# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent ahead-of-time cache for this model's CuTe DSL kernels.

`cute.compile` traces Python into MLIR before any cache lookup, and the
model's call sites compile with `compile_only`, which disables the DSL's own
file cache. With speculative decoding and many CUDA-graph sizes, startup spends
tens of minutes compiling the same kernels on every worker.

When `VLLM_CUTE_AOT=1`, `cute.compile` calls made from this package are
keyed *before* tracing:

- the GPU architecture, the CUTLASS DSL, torch and Python versions, and a
  hash of every source file of this model package;
- the kernel object's class and its configuration attributes;
- every argument's type and layout, and the compile options.

On a hit the exported object file is loaded and no tracing or compilation
happens. On a miss the kernel is compiled through a generated adapter whose
entry point has an annotated signature (the CUTLASS DSL C export requires it;
the model's kernels take `*args`), then exported. Anything the key cannot
describe exactly (plain Python values passed as compile-time constants, unknown
argument or attribute types, extra keyword arguments) is compiled as before and
never cached, so a key can only ever match an identical compilation.

The directory defaults to `<CUTE_DSL_CACHE_DIR>/vllm-aot` so that the CuTe DSL
cache artifact a model-transfer service already carries between workers also
carries these kernels.
"""

from __future__ import annotations

import enum
import functools
import hashlib
import importlib.util
import inspect
import json
import os
import sys
import tempfile
import threading
import time
from getpass import getuser
from pathlib import Path

from vllm.logger import init_logger

logger = init_logger(__name__)

_PACKAGE = __name__.rsplit(".", 1)[0]  # vllm.models.kimi_k3.nvidia
_PACKAGE_ROOT = Path(__file__).resolve().parent.parent  # vllm/models/kimi_k3
_FORMAT = 1
_lock = threading.Lock()
_stats = {"hit": 0, "miss": 0, "skip": 0, "hit_s": 0.0, "miss_s": 0.0}
_skip_reasons: dict[str, int] = {}


class _Uncacheable(Exception):
    pass


def enabled() -> bool:
    return os.environ.get("VLLM_CUTE_AOT", "0") == "1"


def cache_dir() -> Path:
    configured = os.environ.get("VLLM_CUTE_AOT_DIR")
    if configured:
        return Path(configured)
    base = os.environ.get("CUTE_DSL_CACHE_DIR")
    if not base:
        try:
            user = getuser()
        except (KeyError, OSError):
            user = str(os.getuid())
        base = str(Path(tempfile.gettempdir()) / user / "cutlass_python_cache")
    return Path(base) / "vllm-aot"


@functools.cache
def _fingerprint() -> str:
    import cutlass
    import torch

    h = hashlib.sha256()
    h.update(f"format={_FORMAT};py{sys.version_info[:2]};".encode())
    h.update(f"cutlass={cutlass.__version__};torch={torch.__version__};".encode())
    h.update(f"cuda={torch.version.cuda};".encode())
    for src in sorted(_PACKAGE_ROOT.rglob("*.py")):
        h.update(src.relative_to(_PACKAGE_ROOT).as_posix().encode())
        data = src.read_bytes()
        h.update(len(data).to_bytes(8, "little"))
        h.update(data)
    return h.hexdigest()[:24]


def _arch() -> str:
    import torch

    major, minor = torch.cuda.get_device_capability()
    return f"sm{major}{minor}"


def _canon(value, depth=0):
    """A deterministic, type-tagged description of a configuration value."""
    if depth > 6:
        raise _Uncacheable("config nesting too deep")
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return [type(value).__name__, repr(value)]
    if isinstance(value, enum.Enum):
        return [
            "enum",
            f"{type(value).__module__}.{type(value).__qualname__}",
            value.name,
        ]
    if isinstance(value, (tuple, list)):
        return [type(value).__name__, [_canon(v, depth + 1) for v in value]]
    if isinstance(value, (frozenset, set)):
        return ["set", sorted(json.dumps(_canon(v, depth + 1)) for v in value)]
    if isinstance(value, dict):
        items = sorted((repr(k), _canon(v, depth + 1)) for k, v in value.items())
        return ["dict", items]
    if isinstance(value, type):
        return ["type", f"{value.__module__}.{value.__qualname__}"]
    mod = type(value).__module__ or ""
    if mod.startswith("torch") and type(value).__name__ == "dtype":
        return ["torch.dtype", str(value)]
    if mod.startswith("torch") and type(value).__name__ == "device":
        return ["torch.device", str(value)]
    if inspect.isfunction(value) or inspect.isbuiltin(value):
        if "<locals>" in value.__qualname__ or "<lambda>" in value.__qualname__:
            raise _Uncacheable(f"local function {value.__qualname__}")
        return ["func", f"{value.__module__}.{value.__qualname__}"]
    if mod.startswith("cutlass") and _is_numeric(value):
        return ["cutlass", type(value).__qualname__, repr(value)]
    if hasattr(value, "__dict__") and not mod.startswith(("torch", "cutlass", "cuda")):
        state = {k: v for k, v in vars(value).items() if not k.startswith("__")}
        return ["obj", f"{mod}.{type(value).__qualname__}", _canon(state, depth + 1)]
    raise _Uncacheable(f"config value {mod}.{type(value).__qualname__}")


def _is_numeric(value) -> bool:
    import cutlass

    return isinstance(value, cutlass.Numeric)


def _arg_spec(arg):
    """(annotation, key description) of one runtime argument."""
    import cutlass

    name = type(arg).__name__
    mod = type(arg).__module__ or ""
    if "FakeStream" in name or (mod.startswith("cuda") and name == "CUstream"):
        return "cuda.CUstream", ["stream"]
    if isinstance(arg, cutlass.Numeric):
        return f"cutlass.{name}", ["scalar", name]
    if mod.startswith("cutlass") and name in ("_FakeTensor", "_Tensor"):
        # Everything the compiled code may specialize on; never the address.
        fields: list[list[str | None]] = []
        for attr in (
            "element_type",
            "memspace",
            "shape",
            "stride",
            "dynamic_shapes_mask",
            "_assumed_align",
            "_use_32bit_stride",
            "_is_dynamic",
        ):
            try:
                fields.append([attr, str(getattr(arg, attr))])
            except AttributeError:
                fields.append([attr, None])
            except Exception as exc:
                raise _Uncacheable(
                    f"tensor attribute {attr} {type(exc).__name__}"
                ) from exc
        if name == "_Tensor" and getattr(arg, "_memref_desc", None) is not None:
            raise _Uncacheable("argument _Tensor-with-memref")
        return "cute.Tensor", ["tensor", name, fields]
    raise _Uncacheable(f"argument {mod}.{name}")


def _key(kernel, args, options) -> tuple[str, list[str]]:
    annotations, described = [], []
    for arg in args:
        annotation, spec = _arg_spec(arg)
        annotations.append(annotation)
        described.append(spec)
    payload = json.dumps(
        [_fingerprint(), _arch(), options or "", _canon(kernel), described],
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode()).hexdigest(), annotations


def _adapter(inner, annotations):
    names = [f"a{i}" for i in range(len(annotations))]
    signature = ", ".join(f"{n}: {a}" for n, a in zip(names, annotations))
    source = (
        "import cutlass\n"
        "import cutlass.cute as cute\n"
        "import cuda.bindings.driver as cuda\n\n\n"
        "class Adapter:\n"
        "    def __init__(self, inner):\n"
        "        self.inner = inner\n\n"
        "    @cute.jit\n"
        f"    def __call__(self, {signature}):\n"
        f"        self.inner({', '.join(names)})\n"
    )
    digest = hashlib.sha256(source.encode()).hexdigest()[:16]
    directory = cache_dir() / "adapters"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"adapter_{digest}.py"
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(source)
        os.replace(tmp, path)
    name = f"_vllm_cute_aot_adapter_{digest}"
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module.Adapter(inner)


def _load(path: Path, symbol: str):
    import cutlass.cute.runtime as rt

    module = rt.load_module(str(path), enable_tvm_ffi=False)
    return getattr(module, symbol)


def _label(kernel) -> str:
    return f"{type(kernel).__module__.rsplit('.', 1)[-1]}.{type(kernel).__qualname__}"


def _count(kind: str, seconds: float = 0.0, reason: str | None = None) -> None:
    with _lock:
        _stats[kind] += 1
        if kind in ("hit", "miss"):
            _stats[f"{kind}_s"] += seconds
        if reason:
            _skip_reasons[reason] = _skip_reasons.get(reason, 0) + 1
        total = _stats["hit"] + _stats["miss"] + _stats["skip"]
        if total % 25 == 0:
            logger.info(
                "CuTe AOT cache: %d hits (%.1f s), %d misses (%.1f s), %d skipped %s",
                _stats["hit"],
                _stats["hit_s"],
                _stats["miss"],
                _stats["miss_s"],
                _stats["skip"],
                dict(sorted(_skip_reasons.items())),
            )


def compile_cached(original, kernel, *args, **kwargs):
    options = kwargs.pop("options", None)
    if kwargs:
        _count("skip", reason="kwargs")
        return (
            original(kernel, *args, options=options, **kwargs)
            if options
            else original(kernel, *args, **kwargs)
        )
    try:
        digest, annotations = _key(kernel, args, options)
    except _Uncacheable as exc:
        reason = str(exc).split(" ", 1)[0] + " " + str(exc).rsplit(".", 1)[-1]
        _count("skip", reason=reason)
        return (
            original(kernel, *args, options=options)
            if options
            else original(kernel, *args)
        )
    symbol = f"k{digest[:20]}"
    directory = cache_dir() / _fingerprint() / _arch()
    obj = directory / f"{symbol}.o"
    start = time.monotonic()
    if obj.exists():
        try:
            fn = _load(obj, symbol)
            _count("hit", time.monotonic() - start)
            return fn
        except Exception as exc:  # corrupt or incompatible: recompile
            logger.warning(
                "CuTe AOT cache: load failed for %s (%s); recompiling", obj.name, exc
            )
    adapter = _adapter(kernel, annotations)
    compiled = (
        original(adapter, *args, options=options)
        if options
        else original(adapter, *args)
    )
    try:
        directory.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{symbol}.", dir=directory))
        compiled.export_to_c(str(staging), symbol, function_prefix=symbol)
        os.replace(staging / f"{symbol}.h", directory / f"{symbol}.h")
        os.replace(staging / f"{symbol}.o", obj)
        (directory / f"{symbol}.json").write_text(
            json.dumps({"kernel": _label(kernel)})
        )
        staging.rmdir()
    except Exception as exc:
        logger.warning("CuTe AOT cache: export failed for %s (%s)", _label(kernel), exc)
    _count("miss", time.monotonic() - start)
    return compiled


def install() -> None:
    """Route `cute.compile` calls made from this package through the cache."""
    if not enabled():
        return
    import cutlass.cute as cute

    original = cute.compile
    if getattr(original, "_vllm_cute_aot", False):
        return

    class _Compile:
        _vllm_cute_aot = True

        def __call__(self, kernel, *args, **kwargs):
            caller = sys._getframe(1).f_globals.get("__name__", "")
            if caller.startswith(_PACKAGE) and caller != __name__:
                return compile_cached(original, kernel, *args, **kwargs)
            return original(kernel, *args, **kwargs)

        def __getitem__(self, item):
            return original[item]

        def __getattr__(self, name):
            return getattr(original, name)

    cute.compile = _Compile()
    logger.info("CuTe AOT cache enabled: %s", cache_dir() / _fingerprint())
