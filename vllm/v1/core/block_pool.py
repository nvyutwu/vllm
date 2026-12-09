# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import os
import time
import weakref
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Protocol

from vllm.distributed.kv_events import (
    MEDIUM_GPU,
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    KVCacheEvent,
)
from vllm.logger import init_logger
from vllm.multimodal.utils import get_mm_features_in_window
from vllm.utils.gc_utils import gc_untrack
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    ExternalBlockHash,
    FreeKVCacheBlockQueue,
    KVCacheBlock,
    generate_block_hash_extra_keys,
    generate_lookahead_block_hash_extra_keys,
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
    maybe_convert_block_hash,
    resolve_block_hashes,
    to_event_extra_keys,
)
from vllm.v1.request import Request

logger = init_logger(__name__)

# ---------------------------------------------------------------------------
# RHDIAG: env-gated P/D corruption diagnostics. Every hook in the patch is
# guarded by one of these module constants; with the env vars unset nothing
# below is called and behavior is unchanged.
# ---------------------------------------------------------------------------


def _rhdiag_flag(name: str) -> bool:
    return os.environ.get(name, "0") not in ("", "0", "false", "False")


RHDIAG_LIFECYCLE = _rhdiag_flag("RH_DIAG_LIFECYCLE")
RHDIAG_NAN_CHECK = _rhdiag_flag("RH_DIAG_NAN_CHECK")
RHDIAG_STATE_FINITE = _rhdiag_flag("RH_DIAG_STATE_FINITE")
RHDIAG_RECV_FINITE = _rhdiag_flag("RH_DIAG_RECV_FINITE")
RHDIAG_POISON = _rhdiag_flag("RH_DIAG_POISON")
RHDIAG_BLOCK0 = _rhdiag_flag("RH_DIAG_BLOCK0")
RHDIAG_BLOCK0_EVERY = int(os.environ.get("RH_DIAG_BLOCK0_EVERY", "200") or 200)
RHDIAG_LAYER_NAN = _rhdiag_flag("RH_DIAG_LAYER_NAN")
# Worker-side events are logged from TP/global rank 0 only unless this is set.
RHDIAG_ALL_RANKS = _rhdiag_flag("RH_DIAG_ALL_RANKS")
# Worker step counter (incremented once per real model-runner step).
RHDIAG_WSTEP = [0]
# (name, module) of models that own a `_rhdiag_layer_nan` flag buffer.
rhdiag_layer_nan_bufs: list[tuple[str, Any]] = []
RHDIAG_WORKER_ANY = (
    RHDIAG_LIFECYCLE
    or RHDIAG_NAN_CHECK
    or RHDIAG_STATE_FINITE
    or RHDIAG_RECV_FINITE
    or RHDIAG_POISON
    or RHDIAG_BLOCK0
    or RHDIAG_LAYER_NAN
)

_rhdiag_logger = init_logger("vllm.rhdiag")


def rhdiag_emit(ev: str, **fields: Any) -> None:
    """One grep-able line: `RHDIAG {"ev":...,"ts":...,...}`."""
    rec = {"ev": ev, "ts": round(time.time(), 6)}
    rec.update(fields)
    try:
        line = json.dumps(rec, separators=(",", ":"), default=str)
    except Exception:  # pragma: no cover - diagnostics must never raise
        line = str(rec)
    _rhdiag_logger.info("RHDIAG %s", line)


_rhdiag_rank_cache: list[int] = []


def rhdiag_rank() -> int:
    """Global rank (0 when torch.distributed is not initialized)."""
    if _rhdiag_rank_cache:
        return _rhdiag_rank_cache[0]
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            _rhdiag_rank_cache.append(dist.get_rank())
            return _rhdiag_rank_cache[0]
    except Exception:
        pass
    return 0


def rhdiag_log_this_rank() -> bool:
    return RHDIAG_ALL_RANKS or rhdiag_rank() == 0


# Scheduler-side context. The EngineCore scheduler is single threaded, so a
# plain stack is enough. Entries: dict(req=..., grp=..., mgr=..., why=...).
_rhdiag_ctx: list[dict[str, Any]] = []
# The Scheduler registers itself so pool events carry its step counters.
_rhdiag_sched: list[Any] = []


class rhdiag_ctx:
    """Context manager tagging block-pool events with owner and reason."""

    __slots__ = ("entry",)

    def __init__(self, **entry: Any) -> None:
        self.entry = entry

    def __enter__(self) -> None:
        _rhdiag_ctx.append(self.entry)

    def __exit__(self, *exc: Any) -> None:
        _rhdiag_ctx.pop()


def rhdiag_sched_fields() -> dict[str, Any]:
    if not _rhdiag_sched:
        return {}
    s = _rhdiag_sched[0]
    return {
        "sseq": getattr(s, "sched_step_seq", None),
        "pseq": getattr(s, "processed_step_seq", None),
        "step": getattr(s, "_rhdiag_step", None),
    }


def _rhdiag_ctx_fields() -> dict[str, Any]:
    out: dict[str, Any] = {}
    whys: list[Any] = []
    for entry in _rhdiag_ctx:
        for k, v in entry.items():
            if k == "why":
                if not whys or whys[-1] != v:
                    whys.append(v)
            elif v is not None:
                out[k] = v
    out["why"] = "/".join(whys) if whys else "?"
    return out


_rhdiag_counter = [0]


def rhdiag_pool_event(ev: str, **fields: Any) -> None:
    _rhdiag_counter[0] += 1
    rec = _rhdiag_ctx_fields()
    rec.update(rhdiag_sched_fields())
    rec.update(fields)
    rhdiag_emit(ev, **rec)


class CachedBlockListener(Protocol):
    """Observer of prefix-cache keys (`--publish-unresumable-removals`)."""

    def on_cached(
        self,
        request: Request,
        block_hash: BlockHashWithGroupId,
        num_tokens: int | None,
        added: bool,
    ) -> None: ...

    def on_evicted(
        self,
        block: KVCacheBlock,
        block_hashes: list[BlockHashWithGroupId],
        num_tokens: int | None,
    ) -> None: ...

    def flush(self) -> None: ...


class BlockHashToBlockMap:
    """Cache of blocks that are used for prefix caching, from block hash to
    one or more cached blocks of the pool.

    A cached block is a full block with a block hash that can be used
    for prefix caching.
    The cached block may be used by running requests or in the
    free_block_queue that could potentially be evicted.

    NOTE #1: We currently don't de-duplicate the blocks in the cache,
    meaning that if a block becomes full and is cached, we don't check
    if there is already an identical block in the cache. This is because
    we want to make sure the allocated block IDs won't change so that
    block tables are append-only.
    NOTE #2: Entries hold block ids, not blocks: the cyclic GC does not track a
    dict of only bytes and ints, so cached blocks add nothing to each collection.
    """

    def __init__(self, blocks: list[KVCacheBlock]):
        self._blocks = blocks
        # Block id of one block per key.
        # Also untracked explicitly: Python 3.14+ no longer untracks dicts of
        # atomic values by itself.
        self._cache: dict[BlockHashWithGroupId, int] = gc_untrack({})
        # All block ids, in insertion order, of keys cached by several blocks.
        # Kept apart so that `_cache` holds no containers.
        self._dup_ids: dict[BlockHashWithGroupId, dict[int, None]] = {}

    def get_one_block(self, key: BlockHashWithGroupId) -> KVCacheBlock | None:
        """Gets any block with the given block hash key."""
        block_id = self._cache.get(key)
        return None if block_id is None else self._blocks[block_id]

    def contain(self, key: BlockHashWithGroupId, block_id: int) -> bool:
        """Checks whether the key maps to the given block ID."""
        dup_ids = self._dup_ids.get(key)
        if dup_ids is not None:
            return block_id in dup_ids
        return self._cache.get(key) == block_id

    def insert(self, key: BlockHashWithGroupId, block: KVCacheBlock) -> None:
        """Inserts the KVCacheBlock to the cache"""
        block_id = self._cache.setdefault(key, block.block_id)
        if block_id != block.block_id:
            self._dup_ids.setdefault(key, {block_id: None})[block.block_id] = None

    def pop(self, key: BlockHashWithGroupId, block_id: int) -> KVCacheBlock | None:
        """Pops block_id from the blocks cached under key, if it is there."""
        dup_ids = self._dup_ids.get(key)
        if dup_ids is None:
            if self._cache.get(key) != block_id:
                return None
            del self._cache[key]
        else:
            if dup_ids.pop(block_id, False) is False:
                return None
            self._cache[key] = next(iter(dup_ids))
            if len(dup_ids) == 1:
                del self._dup_ids[key]
        return self._blocks[block_id]

    def num_blocks(self, key: BlockHashWithGroupId) -> int:
        """Number of blocks the key maps to."""
        dup_ids = self._dup_ids.get(key)
        if dup_ids is not None:
            return len(dup_ids)
        return 1 if key in self._cache else 0

    def __len__(self) -> int:
        return len(self._cache)

    def clear(self) -> None:
        self._cache.clear()
        self._dup_ids.clear()


class BlockPool:
    """BlockPool that manages KVCacheBlocks.
    It provides methods to allocate, free and cache the kv cache blocks. The
    free_block_queue stores the free blocks in eviction order to enable
    allocation, free, and cache eviction. The cached_block_hash_to_block
    maps between block hash and cached block to support finding cached blocks
    by their block hash.

    Args:
        num_gpu_blocks: The number of blocks in the pool.
        enable_caching: Whether to enable prefix caching.
        hash_block_size: The block size of which the block hashes are computed.
            The actual block size usually equals hash_block_size, but in cases
            where different KV cache groups have different block sizes, the
            actual block size can be a multiple of hash_block_size.
        enable_kv_cache_events: Whether to enable kv cache events.
        metrics_collector: Optional metrics collector for tracking block residency.
        num_hash_lookahead_tokens: Tokens after each block covered by its hash.
        medium: Storage medium reported in KV cache events.

    """

    def __init__(
        self,
        num_gpu_blocks: int,
        enable_caching: bool,
        hash_block_size: int,
        enable_kv_cache_events: bool = False,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
        medium: str = MEDIUM_GPU,
    ):
        assert isinstance(num_gpu_blocks, int) and num_gpu_blocks > 0
        self.num_gpu_blocks = num_gpu_blocks
        self.medium = medium
        self.enable_caching = enable_caching
        self.hash_block_size = hash_block_size
        self.num_hash_lookahead_tokens = num_hash_lookahead_tokens
        self._weak_self = weakref.ref(self)
        # All kv-cache blocks.
        self.blocks: list[KVCacheBlock] = [
            KVCacheBlock(idx, pool=self._weak_self) for idx in range(num_gpu_blocks)
        ]
        # Free block queue that constructs and manipulates a doubly linked
        # list of free blocks (including eviction candidates when caching is
        # enabled).
        self.free_block_queue = FreeKVCacheBlockQueue(self.blocks)

        # Cache for block lookup
        self.cached_block_hash_to_block: BlockHashToBlockMap = BlockHashToBlockMap(
            self.blocks
        )
        self.cached_block_hashes_by_block: dict[int, set[BlockHashWithGroupId]] = {}
        # Keys registered without a KV event (engine-local lookup aliases), by
        # block id; their removal emits no event either.
        self.silent_block_hashes_by_block: dict[int, set[BlockHashWithGroupId]] = {}
        # `--publish-unresumable-removals`: told about newly cached keys and
        # real evictions (reuse by `get_new_blocks`, `evict_blocks`).
        self.cached_block_listener: CachedBlockListener | None = None
        # Cached blocks whose key already had a `BlockRemoved` published
        # while the data stayed cached (it could not be resumed). Their later
        # removal publishes nothing more. {block_id: key}
        self.unpublished_block_hashes: dict[int, BlockHashWithGroupId] = {}

        # To represent a placeholder block with block_id=0.
        # The ref_cnt of null_block is not maintained, needs special care to
        # avoid freeing it.
        self.null_block = self.free_block_queue.popleft()
        self.null_block.is_null = True

        self.enable_kv_cache_events = enable_kv_cache_events
        self.kv_event_queue: list[KVCacheEvent] = []

        self.metrics_collector = metrics_collector
        # Callbacks for blocks released with ``unpin_blocks`` whose contents
        # are still being read until the pool reuses them.
        self._reuse_watchers: dict[int, Callable[[KVCacheBlock], None]] = {}

    def get_cached_block(
        self, block_hash: BlockHash, kv_cache_group_ids: list[int]
    ) -> list[KVCacheBlock] | None:
        """Get the cached block by the block hash for each group in
        `kv_cache_group_ids`, or None if cache miss for any group.
        If there are duplicated blocks, we return the first block in the cache.

        Args:
            block_hash: The hash value of the block.
            kv_cache_group_ids: The ids of the KV cache groups.

        Returns:
            The cached blocks if exists, or None.

        """
        cached_blocks = []
        for group_id in kv_cache_group_ids:
            block_hash_with_group_id = make_block_hash_with_group_id(
                block_hash, group_id
            )
            block = self.cached_block_hash_to_block.get_one_block(
                block_hash_with_group_id
            )
            if not block:
                return None
            cached_blocks.append(block)
        return cached_blocks

    def cache_full_blocks(
        self,
        request: Request,
        blocks: list[KVCacheBlock],
        num_cached_blocks: int,
        num_full_blocks: int,
        block_size: int,
        kv_cache_group_id: int,
        block_mask: list[bool] | None = None,
    ) -> None:
        """Cache a list of full blocks for prefix caching.
        This function takes a list of blocks that will have their block hash
        metadata to be updated and cached. Given a request, it updates the
        metadata for each block and caching it in the
        `cached_block_hash_to_block`.
        The block hashes values are computed by the Request object immediately
        when it is created and when new tokens are appended.

        Args:
            request: The request to cache the blocks.
            blocks: All blocks in the request.
            num_cached_blocks: The number of blocks that are already cached.
            num_full_blocks: The number of blocks that are full and should
                be cached after this function.
            block_size: Number of tokens in each block.
            kv_cache_group_id: The id of the KV cache group.
            block_mask: Optional mask aligned with
                `blocks[num_cached_blocks:num_full_blocks]`. When provided,
                blocks where the mask is False are skipped (treated like null
                blocks). Used by groups whose `find_longest_cache_hit` only
                consults a subset of blocks (e.g. SWA tail-window), so blocks
                that can never serve a hit stay out of the prefix-cache hash
                map.

        """
        if num_cached_blocks >= num_full_blocks:
            return
        new_full_blocks = blocks[num_cached_blocks:num_full_blocks]
        assert block_mask is None or len(block_mask) == len(new_full_blocks)
        block_hashes = resolve_block_hashes(
            request.block_hashes, self.hash_block_size, block_size
        )

        new_block_hashes = block_hashes[num_cached_blocks:]
        new_hashes: list[ExternalBlockHash] | None = (
            [] if self.enable_kv_cache_events else None
        )
        # Appended per block below: much cheaper than packing the group id each time.
        group_suffix = make_block_hash_with_group_id(BlockHash(b""), kv_cache_group_id)
        for i, blk in enumerate(new_full_blocks):
            # Some blocks may be null or masked out when enabling sparse attention
            # like sliding window attention, or Mamba models with prefix caching.
            # We skip null blocks here.
            if blk.is_null or (block_mask is not None and not block_mask[i]):
                continue
            block_hash = new_block_hashes[i]
            num_hash_tokens = (num_cached_blocks + i + 1) * block_size

            # Update and added the full block to the cache.
            block_hash_with_group_id = BlockHashWithGroupId(block_hash + group_suffix)
            listener = self.cached_block_listener
            added = listener is not None and (
                self.cached_block_hash_to_block.get_one_block(block_hash_with_group_id)
                is None
            )
            if blk.block_hash is not None:
                # The only valid case where a "new full block" already has a
                # hash is partial->full promotion of the same cache block.
                assert (
                    blk.block_hash_num_tokens is not None
                    and blk.block_hash_num_tokens < num_hash_tokens
                )
                self._remove_cached_block_hashes_with_events(blk)
            self._insert_block_hash(
                block_hash_with_group_id,
                blk,
                num_tokens=num_hash_tokens,
            )
            if listener is not None:
                listener.on_cached(
                    request, block_hash_with_group_id, num_hash_tokens, added
                )
            if new_hashes is not None:
                new_hashes.append(maybe_convert_block_hash(block_hash))

        if self.enable_kv_cache_events:
            if num_cached_blocks == 0:
                parent_block_hash: ExternalBlockHash | None = None
            else:
                parent_block_hash = maybe_convert_block_hash(
                    block_hashes[num_cached_blocks - 1]
                )

            # Calculate token range for the blocks being cached
            start_token_idx = num_cached_blocks * block_size
            end_token_idx = num_full_blocks * block_size

            # Generate extra keys for each block individually.
            # Each block may have different extra_keys (e.g., different MM
            # features, or cache_salt only for the first block).
            # Skip null/masked-out blocks to match the length of new_hashes.
            extra_keys_list: list[tuple[Any, ...] | None] = []
            lookahead_token_ids: list[list[int]] | None = (
                [] if self.num_hash_lookahead_tokens else None
            )
            curr_mm_idx = 0
            for i in range(num_cached_blocks, num_full_blocks):
                if blocks[i].is_null:
                    continue
                if block_mask is not None and not block_mask[i - num_cached_blocks]:
                    continue
                block_start = i * block_size
                block_end = block_start + block_size
                extra_keys, curr_mm_idx = self.generate_event_extra_keys(
                    request, block_start, block_end, curr_mm_idx
                )
                extra_keys_list.append(extra_keys)
                if lookahead_token_ids is not None:
                    lookahead_token_ids.append(
                        self.get_lookahead_token_ids(request, block_end)
                    )

            self.kv_event_queue.append(
                self._build_block_stored_event(
                    request,
                    block_hashes=new_hashes,
                    parent_block_hash=parent_block_hash,
                    start_token_idx=start_token_idx,
                    end_token_idx=end_token_idx,
                    block_size=block_size,
                    kv_cache_group_id=kv_cache_group_id,
                    extra_keys_list=extra_keys_list,
                    lookahead_token_ids=lookahead_token_ids,
                )
            )

    def generate_event_extra_keys(
        self, request: Request, start: int, end: int, start_mm_idx: int
    ) -> tuple[tuple[Any, ...] | None, int]:
        # Event extra keys cover the same window as the block hash.
        if self.num_hash_lookahead_tokens:
            return generate_lookahead_block_hash_extra_keys(
                request, start, end, end + self.num_hash_lookahead_tokens, start_mm_idx
            )
        return generate_block_hash_extra_keys(request, start, end, start_mm_idx)

    def get_lookahead_token_ids(self, request: Request, block_end: int) -> list[int]:
        return request.all_token_ids[
            block_end : block_end + self.num_hash_lookahead_tokens
        ]

    def _build_block_stored_event(
        self,
        request: Request,
        block_hashes: list[ExternalBlockHash] | None,
        parent_block_hash: ExternalBlockHash | None,
        start_token_idx: int,
        end_token_idx: int,
        block_size: int,
        kv_cache_group_id: int,
        extra_keys_list: list[tuple[Any, ...] | None],
        lookahead_token_ids: list[list[int]] | None,
    ) -> BlockStored:
        """Build a `BlockStored` KV event for `request`.

        Shared by `cache_full_blocks` (newly cached blocks) and
        `emit_cached_block_events` (prefix-cache-reused blocks) so both emit
        identical event shapes for downstream consumers.
        """
        return BlockStored(
            block_hashes=block_hashes,
            parent_block_hash=parent_block_hash,
            token_ids=request.all_token_ids[start_token_idx:end_token_idx],
            block_size=block_size,
            lora_id=request.lora_request.adapter_id if request.lora_request else None,
            medium=self.medium,
            lora_name=request.lora_request.name if request.lora_request else None,
            extra_keys=to_event_extra_keys(extra_keys_list),
            group_idx=kv_cache_group_id,
            session_id=request.session_id,
            lookahead_token_ids=lookahead_token_ids,
        )

    def emit_cached_block_events(
        self,
        request: Request,
        num_cached_blocks: int,
        block_size: int,
        kv_cache_group_id: int,
    ) -> None:
        """Generate BlockStored events for blocks reused from prefix cache.

        Unlike cache_full_blocks(), this does NOT modify block state —
        the blocks are already cached. It only generates events so that
        external consumers (e.g. gateway) can learn about reused blocks.

        Args:
            request: The request whose prefix cache blocks were reused.
            num_cached_blocks: Number of blocks that were cache hits.
            block_size: Number of tokens per block.
            kv_cache_group_id: The KV cache group ID.

        """
        if not self.enable_kv_cache_events or num_cached_blocks == 0:
            return

        block_hashes = resolve_block_hashes(
            request.block_hashes, self.hash_block_size, block_size
        )

        # Collect external hashes and extra_keys for cached blocks.
        cached_hashes: list[ExternalBlockHash] = []
        extra_keys_list: list[tuple[Any, ...] | None] = []
        lookahead_token_ids: list[list[int]] | None = (
            [] if self.num_hash_lookahead_tokens else None
        )
        curr_mm_idx = 0
        for i in range(num_cached_blocks):
            block_start = i * block_size
            block_end = block_start + block_size
            cached_hashes.append(maybe_convert_block_hash(block_hashes[i]))
            extra_keys, curr_mm_idx = self.generate_event_extra_keys(
                request, block_start, block_end, curr_mm_idx
            )
            extra_keys_list.append(extra_keys)
            if lookahead_token_ids is not None:
                lookahead_token_ids.append(
                    self.get_lookahead_token_ids(request, block_end)
                )

        if not cached_hashes:
            return

        # Prefix-cache hits always form a contiguous prefix starting at block 0,
        # so the first (and thus the whole group's) parent block hash is None.
        parent_block_hash: ExternalBlockHash | None = None
        start_token_idx = 0
        end_token_idx = num_cached_blocks * block_size

        logger.debug(
            "EmitCachedBlock event: block_size=%d, "
            "num_cached_blocks=%d, parent_block_hash=%s, "
            "token_ids_len=%d, group_idx=%s",
            block_size,
            num_cached_blocks,
            parent_block_hash,
            len(request.all_token_ids[start_token_idx:end_token_idx]),
            kv_cache_group_id,
        )

        self.kv_event_queue.append(
            self._build_block_stored_event(
                request,
                block_hashes=cached_hashes,
                parent_block_hash=parent_block_hash,
                start_token_idx=start_token_idx,
                end_token_idx=end_token_idx,
                block_size=block_size,
                kv_cache_group_id=kv_cache_group_id,
                extra_keys_list=extra_keys_list,
                lookahead_token_ids=lookahead_token_ids,
            )
        )

    def cache_partial_block(
        self,
        request: Request,
        block: KVCacheBlock,
        num_tokens: int,
        kv_cache_group_id: int,
        block_size: int,
        replace_existing_hashes: bool = False,
        emit_events: bool = True,
    ) -> BlockHashWithGroupId | None:
        """Register a partial prefix-cache entry for an existing block.

        Prefix-cache keys normally identify full cache blocks. A partial entry
        makes an existing cache block reachable from a fine-grained prefix
        boundary inside that block without allocating or copying a new
        `KVCacheBlock`.

        The partial entry is lookup metadata owned by `block`. If `block`
        has no primary hash, the key becomes its primary hash. If the block
        already has a primary hash, the partial entry is tracked in
        `cached_block_hashes_by_block` so eviction, reset, and promotion can
        remove every hash key that points to the block.

        Args:
            request: Request whose token IDs and block hashes define the
                partial entry.
            block: Existing cache block to make reachable from the partial
                prefix boundary.
            num_tokens: Prefix length represented by the partial entry. It
                must be a positive multiple of `self.hash_block_size` and
                cannot exceed the request's computed block hashes.
            kv_cache_group_id: KV cache group that owns the partial entry.
            block_size: Cache block size for the owning group. The partial
                entry hash itself is always the prefix-chain hash at
                `num_tokens`; `block_size` must be a multiple of the hash
                block size.
            replace_existing_hashes: Whether the block contents were replaced
                and all existing cache entries must be removed before the new
                entry is registered.
            emit_events: Publish `BlockStored` (and later `BlockRemoved`)
                KV events for a newly registered entry. `False` keeps the
                entry an engine-local lookup alias that external consumers
                never see.

        Returns:
            The hash key with group ID if a partial entry can be registered;
            otherwise `None` for null blocks.

        """
        if block.is_null:
            return None

        assert block_size % self.hash_block_size == 0
        block_hash = self._get_partial_block_hash(request, num_tokens)
        num_hash_blocks = num_tokens // self.hash_block_size
        block_hash_with_group_id = make_block_hash_with_group_id(
            block_hash, kv_cache_group_id
        )
        listener = self.cached_block_listener
        # The key was absent before this call (a new prefix-cache entry).
        added = listener is not None and (
            self.cached_block_hash_to_block.get_one_block(block_hash_with_group_id)
            is None
        )
        already_cached = block.block_hash == block_hash_with_group_id or (
            self.cached_block_hash_to_block.contain(
                block_hash_with_group_id, block.block_id
            )
        )
        if replace_existing_hashes:
            self._remove_cached_block_hashes_with_events(block)
            already_cached = False
        elif (
            not already_cached
            and block.block_hash is not None
            and block.block_hash_num_tokens is not None
            and block.block_hash_num_tokens < num_hash_blocks * self.hash_block_size
        ):
            self._remove_cached_block_hashes_with_events(block)
        self._insert_block_hash(
            block_hash_with_group_id,
            block,
            num_tokens=num_hash_blocks * self.hash_block_size,
        )
        if listener is not None:
            listener.on_cached(
                request,
                block_hash_with_group_id,
                num_hash_blocks * self.hash_block_size,
                added,
            )
        if not emit_events:
            if not already_cached:
                self.silent_block_hashes_by_block.setdefault(block.block_id, set()).add(
                    block_hash_with_group_id
                )
        elif self.enable_kv_cache_events and not already_cached:
            parent_hash, block_start = self._get_partial_block_parent_hash_and_start(
                request, num_tokens, block_size
            )
            parent_block_hash = (
                maybe_convert_block_hash(parent_hash)
                if parent_hash is not None
                else None
            )
            block_end = num_tokens
            curr_mm_idx = 0
            mm_features = request.mm_features
            if block_start > 0 and mm_features:
                last_mm_pos = mm_features[-1].mm_position
                if last_mm_pos.offset + last_mm_pos.length > block_start:
                    curr_mm_idx, _ = get_mm_features_in_window(
                        mm_features, block_start, block_end
                    )
            extra_keys, _ = self.generate_event_extra_keys(
                request, block_start, block_end, curr_mm_idx
            )
            self.kv_event_queue.append(
                BlockStored(
                    block_hashes=[maybe_convert_block_hash(block_hash)],
                    parent_block_hash=parent_block_hash,
                    token_ids=request.all_token_ids[block_start:block_end],
                    block_size=block_end - block_start,
                    lora_id=request.lora_request.adapter_id
                    if request.lora_request
                    else None,
                    medium=self.medium,
                    lora_name=request.lora_request.name
                    if request.lora_request
                    else None,
                    extra_keys=to_event_extra_keys([extra_keys]),
                    group_idx=kv_cache_group_id,
                    session_id=request.session_id,
                    lookahead_token_ids=[
                        self.get_lookahead_token_ids(request, block_end)
                    ]
                    if self.num_hash_lookahead_tokens
                    else None,
                )
            )
        return block_hash_with_group_id

    def _get_partial_block_hash(
        self,
        request: Request,
        num_tokens: int,
    ) -> BlockHash:
        assert num_tokens % self.hash_block_size == 0
        num_hash_blocks = num_tokens // self.hash_block_size
        assert 0 < num_hash_blocks <= len(request.block_hashes)

        # Each hash_block_size hash chains over its full prefix, so the partial
        # entry for any group block size is the hash at that prefix boundary.
        return request.block_hashes[num_hash_blocks - 1]

    def _get_partial_block_parent_hash_and_start(
        self,
        request: Request,
        num_tokens: int,
        block_size: int,
    ) -> tuple[BlockHash | None, int]:
        # The partial entry covers the prefix ending at `num_tokens`, inside
        # physical block `(num_tokens - 1) // block_size`. Parent it on the
        # previous full block's prefix hash, which the full-block event published
        # (a block emits the hash at its end boundary, `block_hashes[k * scale -
        # 1]`). The previous `hash_block_size` boundary is never published when
        # `block_size > hash_block_size`, so an external KV router would reject
        # the entry ("failed to find parent block"). A block-aligned
        # `num_tokens` describes the whole block that ends there.
        num_full_blocks = (num_tokens - 1) // block_size
        if num_full_blocks == 0:
            return None, 0
        scale = block_size // self.hash_block_size
        return (
            request.block_hashes[num_full_blocks * scale - 1],
            num_full_blocks * block_size,
        )

    def _remove_cached_block_hashes(
        self,
        block: KVCacheBlock,
    ) -> list[BlockHashWithGroupId]:
        # A block only has secondary hashes alongside a primary one.
        if block.block_hash is None:
            return []

        block_hashes = [block.block_hash]
        block_hashes.extend(self.cached_block_hashes_by_block.pop(block.block_id, ()))

        removed_hashes: list[BlockHashWithGroupId] = []
        for block_hash in block_hashes:
            if (
                self.cached_block_hash_to_block.pop(block_hash, block.block_id)
                is not None
            ):
                removed_hashes.append(block_hash)
        block.reset_hash()
        return removed_hashes

    def _remove_cached_block_hashes_with_events(
        self,
        block: KVCacheBlock,
    ) -> list[BlockHashWithGroupId]:
        """Remove every hash key of `block` and emit `BlockRemoved` for the
        keys that were published (silent alias keys stay silent)."""
        silent = self.silent_block_hashes_by_block.pop(block.block_id, None)
        removed_hashes = self._remove_cached_block_hashes(block)
        published = (
            [h for h in removed_hashes if h not in silent] if silent else removed_hashes
        )
        if self.unpublished_block_hashes:
            unpublished = self.unpublished_block_hashes.pop(block.block_id, None)
            if unpublished is not None:
                # Its BlockRemoved went out when it became unresumable.
                published = [h for h in published if h != unpublished]
        self._emit_block_removed_events(published)
        return removed_hashes

    def unpublish_block_hash(self, block: KVCacheBlock) -> None:
        """Publish `BlockRemoved` for `block`'s primary key while its data
        stays cached, e.g. a full-attention block no cached state can resume
        through. Its eventual eviction publishes nothing more; see
        `republish_block_hash` for the reverse."""
        assert block.block_hash is not None
        assert block.block_id not in self.unpublished_block_hashes
        self.unpublished_block_hashes[block.block_id] = block.block_hash
        self._emit_block_removed_events([block.block_hash])

    def republish_block_hash(
        self, request: Request, block: KVCacheBlock, block_size: int
    ) -> None:
        """Publish `BlockStored` again for a full block whose key was
        unpublished, from `request`, whose tokens it holds."""
        key = self.unpublished_block_hashes.pop(block.block_id)
        assert key == block.block_hash and block.block_hash_num_tokens is not None
        if not self.enable_kv_cache_events:
            return
        end = block.block_hash_num_tokens
        start = end - block_size
        row = start // block_size
        block_hashes = resolve_block_hashes(
            request.block_hashes, self.hash_block_size, block_size
        )
        assert block_hashes[row] == get_block_hash(key)
        parent = maybe_convert_block_hash(block_hashes[row - 1]) if row else None
        curr_mm_idx = 0
        mm_features = request.mm_features
        if start > 0 and mm_features:
            last_mm_pos = mm_features[-1].mm_position
            if last_mm_pos.offset + last_mm_pos.length > start:
                curr_mm_idx, _ = get_mm_features_in_window(mm_features, start, end)
        extra_keys, _ = self.generate_event_extra_keys(request, start, end, curr_mm_idx)
        self.kv_event_queue.append(
            self._build_block_stored_event(
                request,
                block_hashes=[maybe_convert_block_hash(get_block_hash(key))],
                parent_block_hash=parent,
                start_token_idx=start,
                end_token_idx=end,
                block_size=block_size,
                kv_cache_group_id=get_group_id(key),
                extra_keys_list=[extra_keys],
                lookahead_token_ids=[self.get_lookahead_token_ids(request, end)]
                if self.num_hash_lookahead_tokens
                else None,
            )
        )

    def _emit_block_removed_events(
        self,
        block_hashes: list[BlockHashWithGroupId],
    ) -> None:
        if not self.enable_kv_cache_events:
            return
        for block_hash in block_hashes:
            self.kv_event_queue.append(
                BlockRemoved(
                    block_hashes=[maybe_convert_block_hash(get_block_hash(block_hash))],
                    medium=self.medium,
                    group_idx=get_group_id(block_hash),
                )
            )

    def _insert_block_hash(
        self,
        block_hash_with_group_id: BlockHashWithGroupId,
        block: KVCacheBlock,
        num_tokens: int | None,
    ) -> None:
        if block.block_hash is None:
            # A block without a hash has no entries in the cache yet.
            block.set_block_hash(block_hash_with_group_id, num_tokens=num_tokens)
        elif (
            block.block_hash == block_hash_with_group_id
            or self.cached_block_hash_to_block.contain(
                block_hash_with_group_id, block.block_id
            )
        ):
            return
        else:
            self.cached_block_hashes_by_block.setdefault(block.block_id, set()).add(
                block_hash_with_group_id
            )
        self.cached_block_hash_to_block.insert(block_hash_with_group_id, block)

    def move_block_hashes(
        self,
        src_block: KVCacheBlock,
        dst_block: KVCacheBlock,
    ) -> None:
        """Re-point `src_block`'s prefix-cache entries to `dst_block`.

        Used when the request owning `src_block` keeps writing into it
        : the prefix cache holds a private copy (`dst_block`)
        under the same hashes instead. Entries stay live; no events emitted.
        """
        assert dst_block.block_hash is None
        assert dst_block.block_id not in self.cached_block_hashes_by_block
        num_tokens = src_block.block_hash_num_tokens
        silent = self.silent_block_hashes_by_block.pop(src_block.block_id, None)
        for block_hash in self._remove_cached_block_hashes(src_block):
            # `num_tokens` only applies to the first (primary) insertion.
            self._insert_block_hash(block_hash, dst_block, num_tokens=num_tokens)
        if silent:
            self.silent_block_hashes_by_block[dst_block.block_id] = silent

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        """Get new blocks from the free block pool.

        Note that we do not check block cache in this function.

        Args:
            num_blocks: The number of blocks to allocate.

        Returns:
            A list of new block.

        """
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")

        ret: list[KVCacheBlock] = self.free_block_queue.popleft_n(num_blocks)
        if RHDIAG_LIFECYCLE and ret:
            # Blocks that still carried a prefix-cache hash are evicted (reused
            # cached blocks); unpinned blocks fire a reuse watcher.
            rhdiag_pool_event(
                "alloc",
                blocks=[b.block_id for b in ret],
                evicted=[b.block_id for b in ret if b.block_hash is not None],
                unpinned=[
                    b.block_id for b in ret if b.block_id in self._reuse_watchers
                ],
                pool=self.medium,
            )

        if self._reuse_watchers:
            self._notify_reuse(ret)

        # In order to only iterate the list once, we duplicated code a bit
        if self.enable_caching:
            if self.metrics_collector:
                for block in ret:
                    self._maybe_evict_cached_block(block, notify=True)
                    assert block.ref_cnt == 0
                    block.ref_cnt = 1
                    self.metrics_collector.on_block_allocated(block)
            else:
                for block in ret:
                    # Most blocks were never cached, so skip the call when possible.
                    if block.block_hash is not None:
                        self._maybe_evict_cached_block(block, notify=True)
                    assert block.ref_cnt == 0
                    block.ref_cnt = 1
            if self.cached_block_listener is not None:
                self.cached_block_listener.flush()
        else:
            for block in ret:
                assert block.ref_cnt == 0
                block.ref_cnt = 1
                if self.metrics_collector:
                    self.metrics_collector.on_block_allocated(block)
        return ret

    def _notify_reuse(self, blocks: Iterable[KVCacheBlock]) -> None:
        for block in blocks:
            watcher = self._reuse_watchers.pop(block.block_id, None)
            if watcher is not None:
                watcher(block)

    def unpin_blocks(
        self,
        blocks: Iterable[KVCacheBlock],
        on_reuse: Callable[[KVCacheBlock], None],
    ) -> None:
        """Release references to blocks that stay readable until reused.

        The blocks become last-resort eviction candidates regardless of prefix
        caching: they join the tail of the free queue and count as free.
        `on_reuse` fires when `get_new_blocks` hands a block out (or the
        cache is reset), so the caller can stop reading it.
        """
        released: list[KVCacheBlock] = []
        for block in blocks:
            assert block.ref_cnt > 0 and not block.is_null
            block.ref_cnt -= 1
            self._reuse_watchers[block.block_id] = on_reuse
            if block.ref_cnt == 0:
                released.append(block)
                if self.metrics_collector:
                    self.metrics_collector.on_block_released(block)
        if RHDIAG_LIFECYCLE and released:
            rhdiag_pool_event(
                "free",
                blocks=[b.block_id for b in released],
                unpin=True,
                pool=self.medium,
            )
        self.free_block_queue.append_n(released)

    def deprioritize_blocks(self, blocks: Iterable[KVCacheBlock]) -> None:
        """Deprioritize free blocks so they are evicted after uncached blocks
        but before normal LRU-cached blocks, in FIFO order.

        Blocks still referenced (`ref_cnt > 0`) or not in the free queue are
        left unchanged.
        """
        moved: list[KVCacheBlock] = []
        for block in blocks:
            if block.ref_cnt == 0 and block.prev_free_block is not None:
                self.free_block_queue.remove(block)
                moved.append(block)
        self.free_block_queue.insert_before_cached(moved)

    def _maybe_evict_cached_block(
        self, block: KVCacheBlock, notify: bool = False
    ) -> bool:
        """If a block is cached in `cached_block_hash_to_block`, we reset its hash
        metadata and evict it from the cache.

        Args:
            block: The block to evict.
            notify: Report the eviction to `cached_block_listener` (a real
                eviction, not a re-key of a block its request still writes).

        Returns:
            True if the block is evicted, False otherwise.

        """
        # Clean up metrics tracking first to prevent leaks
        if self.metrics_collector:
            self.metrics_collector.on_block_evicted(block)

        num_tokens = block.block_hash_num_tokens
        evicted_hashes = self._remove_cached_block_hashes_with_events(block)
        if notify and evicted_hashes and self.cached_block_listener is not None:
            self.cached_block_listener.on_evicted(block, evicted_hashes, num_tokens)
        # False if the block had no hash, i.e. eviction was not needed.
        return bool(evicted_hashes)

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        """Touch a block increases its reference count by 1, and may remove
        the block from the free queue. This is used when a block is hit by
        another request with the same prefix.

        Args:
            blocks: A list of blocks to touch.

        """
        if RHDIAG_LIFECYCLE and blocks:
            rhdiag_pool_event(
                "touch",
                blocks=[b.block_id for b in blocks if not b.is_null],
                revived=[
                    b.block_id for b in blocks if not b.is_null and b.ref_cnt == 0
                ],
                pool=self.medium,
            )
        for block in blocks:
            if block.is_null:
                continue
            # ref_cnt=0 means this block is in the free list (i.e. eviction
            # candidate), so remove it.
            if block.ref_cnt == 0:
                self.free_block_queue.remove(block)
            block.ref_cnt += 1
            if self.metrics_collector:
                self.metrics_collector.on_block_accessed(block)

    def is_block_writable(self, block: KVCacheBlock) -> bool:
        """Return whether a block can be mutated by its sole owner."""
        return not block.is_null and block.ref_cnt == 1 and block.block_hash is None

    def free_blocks(
        self, ordered_blocks: Iterable[KVCacheBlock], evict_first: bool = False
    ) -> None:
        """Free a list of blocks. The blocks should be ordered by their
        eviction priority, where the first block will be evicted first.

        Args:
            ordered_blocks: A list of blocks to free ordered by their eviction
                priority.
            evict_first: Also put freed cached blocks at the front of the free
                queue, so they are evicted before other cached blocks. For
                blocks whose contents another tier already holds.

        """
        # Identify blocks with hash (LRU cache) and without it (never match APC)
        blocks_to_evict_last = []
        blocks_to_evict_first = []
        other_pools: dict[BlockPool, list[KVCacheBlock]] = {}
        for block in ordered_blocks:
            if block.is_null:  # never pooled; its ref_cnt is not maintained
                continue
            if block.pool is not None and block.pool is not self._weak_self:
                pool = block.pool()
                if pool is not None:
                    other_pools.setdefault(pool, []).append(block)
                continue
            block.ref_cnt -= 1
            if block.ref_cnt == 0:
                if block.block_hash is None or not self.enable_caching or evict_first:
                    # LIFO reuse of non-cached blocks for better GPU locality,
                    # and of cached ones when asked to evict them first.
                    blocks_to_evict_first.append(block)
                else:
                    # FIFO reuse of cached blocks for LRU eviction behavior.
                    blocks_to_evict_last.append(block)
                    if self.metrics_collector:
                        self.metrics_collector.on_block_released(block)

        if RHDIAG_LIFECYCLE and (blocks_to_evict_first or blocks_to_evict_last):
            # Only blocks whose ref_cnt reached 0 are logged: those are the
            # ones that can be handed out again. `cached` ones keep a hash
            # (prefix-cache hits can revive them via `touch`).
            rhdiag_pool_event(
                "free",
                blocks=[b.block_id for b in blocks_to_evict_first]
                + [b.block_id for b in blocks_to_evict_last],
                cached=[b.block_id for b in blocks_to_evict_last]
                + [
                    b.block_id
                    for b in blocks_to_evict_first
                    if b.block_hash is not None
                ],
                evict_first=evict_first,
                pool=self.medium,
            )
        # Blocks to reuse first are prepended to the front of the free queue.
        self.free_block_queue.prepend_n(blocks_to_evict_first)
        # Blocks to reuse last are appended to the end of the free queue.
        self.free_block_queue.append_n(blocks_to_evict_last)
        for pool, blocks in other_pools.items():
            pool.free_blocks(blocks, evict_first=evict_first)

    def evict_blocks(self, block_ids: set[int]) -> None:
        """Evict blocks from the prefix cache by their block IDs.

        only evicts blocks that are currently cached (have a hash). blocks
        with ref_cnt > 0 are not freed from the block pool, only evicted
        from the prefix cache hash table.

        Args:
            block_ids: Set of block IDs to evict from cache.

        """
        for block_id in block_ids:
            assert block_id < len(self.blocks), (
                f"Invalid block_id {block_id} >= {len(self.blocks)}. "
                f"This indicates a bug in the KV connector - workers should "
                f"only report block IDs that were allocated by the scheduler."
            )
            block = self.blocks[block_id]
            self._maybe_evict_cached_block(block, notify=True)
        if RHDIAG_LIFECYCLE and block_ids:
            rhdiag_pool_event("evict_hash", blocks=sorted(block_ids), pool=self.medium)
        if self.cached_block_listener is not None:
            self.cached_block_listener.flush()

    def reset_prefix_cache(self) -> bool:
        """Reset prefix cache. This function may be used in RLHF
        flows to invalidate prefix caching after the weights are updated,
        or used for resetting prefix caching status for benchmarking.

        Returns:
            bool: True if the prefix cache is successfully reset,
            False otherwise.

        """
        num_used_blocks = self.num_gpu_blocks - self.get_num_free_blocks()
        if num_used_blocks != 1:  # The null block is always marked as used
            logger.warning(
                "Failed to reset prefix cache because some "
                "blocks (%d) are not freed yet",
                num_used_blocks - 1,
            )
            return False

        # Remove all hashes so that no new blocks will hit. Clear in place: a
        # new map created after the startup gc.freeze() would not be frozen.
        self.cached_block_hash_to_block.clear()
        self.cached_block_hashes_by_block.clear()
        self.silent_block_hashes_by_block.clear()
        self.unpublished_block_hashes.clear()
        if self._reuse_watchers:
            self._notify_reuse(
                [self.blocks[block_id] for block_id in list(self._reuse_watchers)]
            )

        # Remove all hashes from all blocks.
        for block in self.blocks:
            block.reset_hash()
        self.free_block_queue.reset_cached_head()

        if self.metrics_collector:
            self.metrics_collector.reset()

        logger.info("Successfully reset prefix cache")

        if self.enable_kv_cache_events:
            self.kv_event_queue.append(AllBlocksCleared())

        return True

    def get_num_free_blocks(self) -> int:
        """Get the number of free blocks in the pool.

        Returns:
            The number of free blocks.

        """
        return self.free_block_queue.num_free_blocks

    def get_num_uncached_free_blocks(self, limit: int) -> int:
        """Count, up to `limit`, the leading uncached free blocks that
        `get_new_blocks` hands out before any cached prefix block."""
        count = 0
        for block in self.free_block_queue.iter_blocks_after(None):
            if count >= limit or block.block_hash is not None:
                break
            count += 1
        return count

    def get_usage(self) -> float:
        """Get the KV cache usage.

        Returns:
            The KV cache usage (between 0.0 and 1.0).

        """
        # Subtract 1 to account for null block.
        total_gpu_blocks = self.num_gpu_blocks - 1
        if not total_gpu_blocks:
            return 0
        return 1.0 - (self.get_num_free_blocks() / total_gpu_blocks)

    def take_events(self) -> list[KVCacheEvent]:
        """Atomically takes all events and clears the queue.

        Returns:
            A list of KV cache events.

        """
        if not self.enable_kv_cache_events:
            return []
        events = self.kv_event_queue
        self.kv_event_queue = []
        return events


# ---------------------------------------------------------------------------
# RHDIAG worker-side tensor helpers (GPU). Only called when an RH_DIAG_* flag
# is set; they import torch lazily so the scheduler never touches CUDA.
# ---------------------------------------------------------------------------


def rhdiag_sync_ok() -> Any:
    """Diagnostics syncs on purpose; keep the sync-debug checker quiet."""
    try:
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        return gpu_sync_allowed()
    except Exception:  # pragma: no cover
        from contextlib import nullcontext

        return nullcontext()


def rhdiag_flatten_tensors(obj: Any, depth: int = 0) -> list[Any]:
    import torch

    if isinstance(obj, torch.Tensor):
        return [obj]
    out: list[Any] = []
    if depth < 3 and isinstance(obj, (list, tuple)):
        for item in obj:
            out.extend(rhdiag_flatten_tensors(item, depth + 1))
    return out


def rhdiag_layer_tensors(vllm_config: Any, layer_name: str) -> list[Any]:
    """Typed per-layer cache views as bound on the attention module."""
    try:
        ctx = vllm_config.compilation_config.static_forward_context
        layer = ctx.get(layer_name)
        if layer is None:
            return []
        return rhdiag_flatten_tensors(getattr(layer, "kv_cache", None))
    except Exception:
        return []


def rhdiag_sample_layers(layer_names: Sequence[str]) -> list[tuple[int, str]]:
    """First, middle and last layer of a group (deduplicated)."""
    n = len(layer_names)
    if n == 0:
        return []
    idxs = sorted({0, n // 2, n - 1})
    return [(i, layer_names[i]) for i in idxs]


def rhdiag_block_stats(tensors: list[Any], block_ids: Sequence[int]) -> list[Any]:
    with rhdiag_sync_ok():
        return _rhdiag_block_stats(tensors, block_ids)


def _rhdiag_block_stats(tensors: list[Any], block_ids: Sequence[int]) -> list[Any]:
    """Per tensor, per block: [block_id, finite, sum, max_abs]. Host syncs."""
    import torch

    out: list[Any] = []
    ids = [int(b) for b in block_ids]
    if not ids:
        return out
    for t in tensors:
        try:
            idx = torch.tensor(ids, device=t.device, dtype=torch.long)
            x = t.index_select(0, idx)
            if not x.dtype.is_floating_point:
                # Raw/quantized byte views: only a byte checksum is meaningful.
                bsum = x.reshape(len(ids), -1).to(torch.int64).sum(dim=1).tolist()
                out.append([[b, None, int(v), None, None] for b, v in zip(ids, bsum)])
                continue
            x = x.float().reshape(len(ids), -1)
            finite = torch.isfinite(x).all(dim=1)
            s = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).sum(dim=1)
            mx = torch.nan_to_num(x.abs(), nan=float("inf")).amax(dim=1)
            zero = (x == 0).all(dim=1)
            rows = torch.stack([finite.float(), s, mx, zero.float()], dim=1).tolist()
            out.append(
                [
                    [b, bool(r[0]), round(r[1], 6), r[2], bool(r[3])]
                    for b, r in zip(ids, rows)
                ]
            )
        except Exception as e:  # pragma: no cover
            out.append({"error": repr(e)})
    return out


RHDIAG_KV_LAYERS = int(os.environ.get("RH_DIAG_KV_LAYERS", "6") or 6)
RHDIAG_KV_CHUNK = int(os.environ.get("RH_DIAG_KV_CHUNK", "64") or 64)
_RHDIAG_KV_LAYOUT_SEEN: set[str] = set()


def rhdiag_sample_kv_layers(layer_names: Sequence[str]) -> list[tuple[int, str]]:
    """RH_DIAG_KV_LAYERS evenly spaced layers of a group, first and last incl."""
    attn = [(i, n) for i, n in enumerate(layer_names) if n.endswith("self_attn.attn")]
    if attn:
        # Packed DSA rows: only the MLA pages are block-indexed like the
        # scheduler's ids (indexer and draft views use 64-slot blocks).
        k = max(1, min(len(attn), RHDIAG_KV_LAYERS))
        idx = sorted({round(i * (len(attn) - 1) / max(1, k - 1)) for i in range(k)})
        return [attn[i] for i in idx]
    n = len(layer_names)
    if n == 0:
        return []
    k = max(1, min(n, RHDIAG_KV_LAYERS))
    idxs = sorted({round(i * (n - 1) / max(1, k - 1)) for i in range(k)})
    return [(i, layer_names[i]) for i in idxs]


def rhdiag_kv_chunk_stats(
    tensors: list[Any], block_ids: Sequence[int], layer_name: str = ""
) -> list[Any]:
    with rhdiag_sync_ok():
        return _rhdiag_kv_chunk_stats(tensors, block_ids, layer_name)


def _rhdiag_kv_chunk_stats(
    tensors: list[Any], block_ids: Sequence[int], layer_name: str
) -> list[Any]:
    """Attention KV: per tensor, per block, [block_id, [byte sum of each
    RH_DIAG_KV_CHUNK-slot chunk along dim 1]]. Chunks fully inside the
    transferred token range must match between sender and receiver; the
    tail of a partially filled block holds unrelated bytes."""
    import torch

    out: list[Any] = []
    ids = [int(b) for b in block_ids]
    if not ids:
        return out
    for ti, t in enumerate(tensors):
        try:
            key = f"{layer_name}#{ti}"
            if key not in _RHDIAG_KV_LAYOUT_SEEN:
                _RHDIAG_KV_LAYOUT_SEEN.add(key)
                rhdiag_emit(
                    "kv_layout",
                    rank=rhdiag_rank(),
                    layer=layer_name,
                    tensor=ti,
                    shape=list(t.shape),
                    stride=list(t.stride()),
                    dtype=str(t.dtype),
                    ptr=int(t.data_ptr()),
                )
            idx = torch.tensor(ids, device=t.device, dtype=torch.long)
            x = t.index_select(0, idx)
            if x.dim() < 2:
                out.append({"error": f"dim {x.dim()}"})
                continue
            nslot = x.shape[1]
            x = x.reshape(len(ids), nslot, -1)
            if x.dtype.is_floating_point:
                x = x.contiguous().view(torch.uint8).reshape(len(ids), nslot, -1)
            x = x.to(torch.int64).sum(dim=2)
            c = RHDIAG_KV_CHUNK
            pad = (-nslot) % c
            if pad:
                x = torch.nn.functional.pad(x, (0, pad))
            sums = x.reshape(len(ids), -1, c).sum(dim=2).tolist()
            out.append([[b, row] for b, row in zip(ids, sums)])
        except Exception as e:  # pragma: no cover
            out.append({"error": repr(e)})
    return out


def rhdiag_poison_blocks(tensors: list[Any], block_ids: Sequence[int]) -> int:
    with rhdiag_sync_ok():
        return _rhdiag_poison_blocks(tensors, block_ids)


def _rhdiag_poison_blocks(tensors: list[Any], block_ids: Sequence[int]) -> int:
    """Fill `block_ids` rows of every tensor with NaN (0xFF bytes for integer
    views, which decode as NaN in fp32/bf16/fp16/fp8-e4m3). Never block 0."""
    import torch

    ids = sorted({int(b) for b in block_ids if int(b) > 0})
    if not ids:
        return 0
    n = 0
    for t in tensors:
        idx = torch.tensor(ids, device=t.device, dtype=torch.long)
        if t.dtype.is_floating_point:
            t.index_fill_(0, idx, float("nan"))
        elif t.dtype == torch.uint8:
            t.index_fill_(0, idx, 255)
        elif t.dtype == torch.int8:
            t.index_fill_(0, idx, -1)
        else:
            continue
        n += 1
    return n
