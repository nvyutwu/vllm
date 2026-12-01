# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark's sequential Markov sampling, one launch per draft step.

`DSparkSpeculator._sample_sequential` runs, for each of the `k` draft steps,
the Markov embedding of the previous token, the bias GEMV over the whole
vocabulary (`markov_w2`: 163840 x 256 BF16, 84 MB, replicated), the add to the
base logits ([R, 163840] written twice), the Gumbel sample (its kernel, a torch
argmax over the block maxima and a gather) and the copy into `draft_tokens`:
about nine launches and three full-vocabulary [R, V] tensors per step.

Here each step is two launches. The step kernel's programs each own 256
vocabulary entries and 16 request rows: they gather the rows' Markov embeddings
(`markov_w1[prev]`), stream their `markov_w2` range in [64, rank] tiles and
multiply all rows at once on the tensor cores (FP32 accumulation), add the base
logits, write the step's logits into the draft logits cache and keep each row's
Gumbel-max over their range. A select launch (one program per row) takes the
first of the largest per-program maxima, which is the step's token: it writes
`draft_tokens` and the next step's previous token.

Exactness: the same sampling as vLLM's loop. The bias is the FP32 dot product of
the embedding and the `markov_w2` row rounded once to the logits dtype (the GEMV
output dtype), the add is one FP32 add rounded to the logits dtype (a BF16 tensor
add), the cache holds the logits before temperature, and the Gumbel noise is
vLLM's own draw (`murmur3` keyed by the request seed mixed with the draft step,
the position before the sampled token plus the draft salt, and the token id),
divided by the temperature exactly as `gumbel_noised_argmax` does. Only the
summation order of the 256-term bias dot product differs from cuBLAS's GEMV, as
any GEMM tiling may; ties keep the first token as vLLM's two-level argmax does.

With a draft watermarker (a Philox `GumbelWatermarker`, the draft key of
`dual_key_gumbel`), the step kernel keys each logit as
`DraftWatermarker.sample` does: the logits divided by the temperature with an
IEEE divide (`logits / temperature` in torch), then, for a watermarked row,
the Philox Gumbel noise of the row's context and the token id under the draft
key (`philox_gumbel_sample`'s `_philox_gumbel_from_logits`), and for a row
the mask skips (deduplicated context, watermarking off, temperature 0) the
request's own draft noise (`gumbel_noised_argmax` without its divide). The
select launch is the block sampler's own `_draft_step_kernel`
(`draft_philox_gumbel_sample`): it takes the first largest per-program
maximum, shifts the row's watermark context and builds the next step's skip
mask, deduplication included. Token choices, the logits cache and the
watermark context state are those of vLLM's loop for the same logits.
"""

import os

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    _log1p_neg_stable,
    murmur3_uniform32,
    murmur3_uniform64,
    spec_step_seed,
)
from vllm.v1.worker.gpu.sample.watermark import (
    _CONTEXT_DOMAIN,
    _UINT32_MASK,
    _UINT32_MASK_VALUE,
    _draft_step_kernel,
    _philox4x32_10,
    _philox_candidate_words,
    _philox_gumbel_from_logits,
    tl_math,
)
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row

logger = init_logger(__name__)

# VLLM_DSPARK_FUSED_WATERMARK=0 sends watermarked draft steps back to vLLM's loop.
_FUSED_WATERMARK = os.environ.get("VLLM_DSPARK_FUSED_WATERMARK", "1") != "0"

# Vocabulary rows of markov_w2 a tile multiplies at a time (tensor-core N).
VT = 64
_DRAFT_NOISE_SALT = 1 << 30


@triton.jit
def _add_rn(a, b):
    # One rounded FP32 add, kept apart from the dot: the compiler would otherwise
    # fold the base logits into the dot's accumulator (another summation order).
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;",
        "=r,r,r",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _gumbel_key(lf, temp, seed, pos, v, USE_FP64: tl.constexpr):
    """`gumbel_noised_argmax`'s key of FP32 logits `lf` (temperature applied
    in FP32, then the draft-salted noise; plain logits at temperature 0)."""
    noisy = temp != 0.0
    lf = tl.where(noisy, lf / temp, lf)
    if USE_FP64:
        lf = lf.to(tl.float64)
        u = murmur3_uniform64(seed, pos, v)
        g = -tl.log(-tl.log(u))
    else:
        u = murmur3_uniform32(seed, pos, v)
        g = -tl.log(-_log1p_neg_stable(u))
    return tl.where(noisy, lf + g, lf)


@triton.jit
def _gumbel_key_divided(lf, temp, seed, pos, v, USE_FP64: tl.constexpr):
    """`gumbel_noised_argmax`'s key with `APPLY_TEMPERATURE=False` of FP32
    logits `lf` the caller already divided by the temperature: the watermark
    sampler's skipped rows, whose logits torch divides before its kernel."""
    noisy = temp != 0.0
    if USE_FP64:
        lf = lf.to(tl.float64)
        u = murmur3_uniform64(seed, pos, v)
        g = -tl.log(-tl.log(u))
    else:
        u = murmur3_uniform32(seed, pos, v)
        g = -tl.log(-_log1p_neg_stable(u))
    return tl.where(noisy, lf + g, lf)


@triton.jit
def _philox_context_state_rows(
    ctx_rows, key_0, key_1, CONTEXT_WIDTH: tl.constexpr, RB: tl.constexpr
):
    """`_philox_context_state` (watermark.py) of RB rows at once: the same
    operations on [RB] vectors (`ctx_rows`: each row's context pointer)."""
    state_0 = tl.full([RB], _CONTEXT_DOMAIN, tl.uint32)
    state_1 = tl.full([RB], CONTEXT_WIDTH, tl.uint32)
    state_2 = tl.full([RB], 0, tl.uint32)
    state_3 = tl.full([RB], 0, tl.uint32)
    for offset in tl.static_range(0, CONTEXT_WIDTH, 4):
        context_0 = tl.load(ctx_rows + offset).to(tl.uint32)
        if offset + 1 < CONTEXT_WIDTH:
            context_1 = tl.load(ctx_rows + offset + 1).to(tl.uint32)
        else:
            context_1 = tl.full([RB], _UINT32_MASK - 1, tl.uint32)
        if offset + 2 < CONTEXT_WIDTH:
            context_2 = tl.load(ctx_rows + offset + 2).to(tl.uint32)
        else:
            context_2 = tl.full([RB], _UINT32_MASK - 2, tl.uint32)
        if offset + 3 < CONTEXT_WIDTH:
            context_3 = tl.load(ctx_rows + offset + 3).to(tl.uint32)
        else:
            context_3 = tl.full([RB], _UINT32_MASK - 3, tl.uint32)
        state_0, state_1, state_2, state_3 = _philox4x32_10(
            (state_0 ^ context_0) & _UINT32_MASK,
            (state_1 ^ context_1) & _UINT32_MASK,
            (state_2 ^ context_2) & _UINT32_MASK,
            (state_3 ^ context_3) & _UINT32_MASK,
            (key_0 ^ offset) & _UINT32_MASK,
            key_1,
        )
    return state_0, state_1, state_2, state_3


@triton.jit
def _gumbel_log_arg32(seed, pos, v):
    """The argument of the outer log of `_gumbel_key`'s FP32 noise
    `-log(-log1p(-u))`: the noise is `-log` of it. The step kernel takes that
    last log itself, so its add to the logits compiles as in
    `gumbel_noised_argmax` (a stored noise, added in another kernel, rounds
    differently: 1 ulp on about a fifth of the keys)."""
    u = murmur3_uniform32(seed, pos, v)
    return -_log1p_neg_stable(u)


@triton.jit
def _markov_noise_kernel(
    noise_ptr,  # [rows_cap, k, V] FP32
    noise_stride0,
    noise_stride1,
    idx_map_ptr,
    idx_stride,
    pos_ptr,
    pos_stride,
    seeds_ptr,
    vocab,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    SALT: tl.constexpr,
):
    # Program (vocabulary block, row * K + step): the step's noise (up to its
    # last log) of one row, which depends only on the request seed, the position
    # and the token id.
    v = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    flat = tl.program_id(1)
    row = (flat // K).to(tl.int64)
    step = flat % K
    req = tl.load(idx_map_ptr + row * idx_stride + step).to(tl.int64)
    seed = spec_step_seed(tl.load(seeds_ptr + req, mask=req >= 0, other=0), step)
    pos = tl.load(pos_ptr + row * pos_stride + step) - 1
    pos = pos.to(tl.int64) + SALT
    arg = _gumbel_log_arg32(seed, pos, v)
    tl.store(
        noise_ptr + row * noise_stride0 + step * noise_stride1 + v, arg, mask=v < vocab
    )


@triton.jit(do_not_specialize=["wm_key0", "wm_key1"])
def _markov_step_kernel(
    prev_tok_ptr,  # the previous step's token of row r at r * prev_stride
    prev_stride,
    input_ids_ptr,
    anchor_idx_ptr,  # [rows] step 0's previous token: input_ids[anchor_idx[r]]
    w1_ptr,  # markov_w1 [V1, RANK]
    w2_ptr,  # markov_w2 [V, RANK]
    base_ptr,  # this step's base logits of row r at r * base_stride + v
    base_stride,
    cache_ptr,  # draft logits [rows, k, V]
    cache_stride0,
    cache_stride1,
    row_map_ptr,  # DraftLogitsCache.row_mapping or None
    idx_map_ptr,  # [rows, k] the row's request state index
    idx_stride,
    pos_ptr,  # [rows, k] the sampled token's position
    pos_stride,
    temp_ptr,
    seeds_ptr,
    out_max_ptr,  # [rows_cap, NB] this step's per-program maxima
    out_arg_ptr,
    noise_ptr,  # [rows_cap, k, V] FP32 ``_gumbel_log_arg32`` (``_markov_noise_kernel``)
    noise_stride0,
    noise_stride1,
    ctx_ptr,  # [rows_cap, CTX_W] the rows' watermark contexts (WM)
    ctx_stride,
    skip_ptr,  # [rows_cap] bool: the row samples unwatermarked this step (WM)
    wm_key0,  # the draft key's low and high 32 bits (WM)
    wm_key1,
    num_rows,
    vocab,
    NB,
    STEP: tl.constexpr,
    RANK: tl.constexpr,
    VB: tl.constexpr,  # vocabulary entries a program owns (multiple of VT)
    VT: tl.constexpr,
    RB: tl.constexpr,  # rows a program holds (tensor-core M)
    USE_FP64: tl.constexpr,
    SALT: tl.constexpr,
    NOISE: tl.constexpr,  # read the precomputed noise instead of hashing
    WM: tl.constexpr,  # key with the draft watermarker (DraftWatermarker.sample)
    CTX_W: tl.constexpr,
):
    # Row chunks of one vocabulary range run as neighbouring programs, so the
    # range's markov_w2 tiles come from L2 for all but the first.
    pid = tl.program_id(1)
    rows = tl.program_id(0) * RB + tl.arange(0, RB)
    rmask = rows < num_rows
    rows64 = rows.to(tl.int64)
    # The previous token of each row: the anchor at step 0, else the select
    # launch's token of the previous step.
    if STEP == 0:
        anchor = tl.load(anchor_idx_ptr + rows, mask=rmask, other=0)
        prev = tl.load(input_ids_ptr + anchor, mask=rmask, other=0).to(tl.int64)
    else:
        prev = tl.load(prev_tok_ptr + rows64 * prev_stride, mask=rmask, other=0)
        prev = prev.to(tl.int64)
    k = tl.arange(0, RANK)
    # [RB, RANK] Markov embeddings of the previous tokens.
    emb = tl.load(
        w1_ptr + prev[:, None] * RANK + k[None, :], mask=rmask[:, None], other=0.0
    )
    req = tl.load(idx_map_ptr + rows64 * idx_stride + STEP, mask=rmask, other=-1)
    req = req.to(tl.int64)
    valid = req >= 0
    crow = draft_logits_row(req, row_map_ptr)
    temp = tl.load(temp_ptr + req, mask=valid, other=0.0).to(tl.float32)
    seed = spec_step_seed(tl.load(seeds_ptr + req, mask=valid, other=0), STEP)
    pos = tl.load(pos_ptr + rows64 * pos_stride + STEP, mask=rmask, other=1) - 1
    pos = pos.to(tl.int64) + SALT
    cmask = rmask & valid & (crow >= 0)
    if WM:
        # The watermark sampler divides by the temperature (1 at temperature
        # 0) in torch, an IEEE divide; div_rn rounds alike.
        tdiv = tl.where(temp == 0.0, 1.0, temp)
        skip = tl.load(skip_ptr + rows64, mask=rmask, other=1) != 0
        any_skip = tl.max(skip.to(tl.int32), axis=0) > 0
        any_wm = tl.min(skip.to(tl.int32), axis=0) == 0
        key0 = wm_key0.to(tl.uint32)
        key1 = wm_key1.to(tl.uint32)
        # Each row's Philox context state (philox_gumbel_sample keys a row
        # once, then each group of four tokens).
        ctx_row = ctx_ptr + tl.where(rmask, rows64, 0) * ctx_stride
        st0, st1, st2, st3 = _philox_context_state_rows(ctx_row, key0, key1, CTX_W, RB)
        st0, st1 = st0[:, None], st1[:, None]
        st2, st3 = st2[:, None], st3[:, None]

    best_val = tl.full([RB], float("-inf"), tl.float64 if USE_FP64 else tl.float32)
    best_idx = tl.zeros([RB], tl.int64)
    v0 = pid * VB
    for t in range(0, VB, VT):
        v = v0 + t + tl.arange(0, VT)
        vmask = v < vocab
        w = tl.load(
            w2_ptr + v[:, None].to(tl.int64) * RANK + k[None, :],
            mask=vmask[:, None],
            other=0.0,
            eviction_policy="evict_last",
        )
        # The bias: one FP32 dot product per (row, token), rounded to the logits
        # dtype like the GEMV output; the add rounds once like a tensor add.
        acc = tl.dot(emb, tl.trans(w))
        bmask = rmask[:, None] & vmask[None, :]
        base = tl.load(
            base_ptr + rows64[:, None] * base_stride + v[None, :],
            mask=bmask,
            other=0.0,
            eviction_policy="evict_first",
        )
        dt = base.dtype
        logits = _add_rn(base.to(tl.float32), acc.to(dt).to(tl.float32)).to(dt)
        tl.store(
            cache_ptr
            + crow[:, None] * cache_stride0
            + STEP * cache_stride1
            + v[None, :],
            logits,
            mask=cmask[:, None] & vmask[None, :],
        )
        if WM:
            lf = tl_math.div_rn(logits.to(tl.float32), tdiv[:, None])
            x = tl.full([RB, VT], float("-inf"), tl.float64 if USE_FP64 else tl.float32)
            if any_wm:
                # philox_gumbel_block_argmax's words: four tokens per Philox
                # call, laid out in token order.
                groups = (v0 + t) // 4 + tl.arange(0, VT // 4)
                groups = groups[None, :] + tl.zeros([RB, VT // 4], tl.int32)
                w0, w1, w2_, w3 = _philox_candidate_words(
                    groups, st0, st1, st2, st3, key0, key1
                )
                words = tl.interleave(tl.interleave(w0, w2_), tl.interleave(w1, w3))
                xw = _philox_gumbel_from_logits(lf, words)
                x = tl.where(skip[:, None], x, xw)
            if any_skip:
                xs = _gumbel_key_divided(
                    lf, temp[:, None], seed[:, None], pos[:, None], v[None, :], USE_FP64
                )
                x = tl.where(skip[:, None], xs, x)
        elif NOISE:
            # ``_gumbel_key``'s FP32 path with the hash and the inner log read
            # back: the same operations, in the same kernel, from the outer log on.
            noisy = temp[:, None] != 0.0
            arg = tl.load(
                noise_ptr
                + rows64[:, None] * noise_stride0
                + STEP * noise_stride1
                + v[None, :],
                mask=bmask & noisy,
                other=1.0,
            )
            lf = logits.to(tl.float32)
            lf = tl.where(noisy, lf / temp[:, None], lf)
            x = tl.where(noisy, lf + -tl.log(arg), lf)
        else:
            x = _gumbel_key(
                logits.to(tl.float32),
                temp[:, None],
                seed[:, None],
                pos[:, None],
                v[None, :],
                USE_FP64,
            )
        x = tl.where(vmask[None, :], x, float("-inf"))
        bv, bi = tl.max(
            x, axis=1, return_indices=True, return_indices_tie_break_left=True
        )
        take = bv > best_val
        best_val = tl.where(take, bv, best_val)
        best_idx = tl.where(take, (v0 + t + bi).to(tl.int64), best_idx)
    tl.store(out_max_ptr + rows64 * NB + pid, best_val, mask=rmask)
    tl.store(out_arg_ptr + rows64 * NB + pid, best_idx, mask=rmask)


@triton.jit
def _markov_select_kernel(
    max_ptr,
    arg_ptr,
    prev_tok_ptr,
    tokens_ptr,
    tokens_stride,
    num_rows,
    NB,
    STEP: tl.constexpr,
    NB_POW2: tl.constexpr,
):
    # Row r's token of step STEP: the first of its largest per-program maxima.
    r = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, NB_POW2)
    m = tl.load(max_ptr + r * NB + j, mask=j < NB, other=float("-inf"))
    best = tl.argmax(m, axis=0, tie_break_left=True)
    tok = tl.load(arg_ptr + r * NB + best)
    tl.store(prev_tok_ptr + r, tok)
    tl.store(tokens_ptr + r * tokens_stride + STEP, tok)


# Vocabulary entries a program owns: 640 programs at 163840, about four per SM
# (GB300, one cold step, us: VB 256 -> 22, 1024 -> 40; a bare markov_w2 read
# streams at 15 us, bytes / 7.5 TB/s + the ~3.5 us kernel boundary).
VB = 256
# Request rows a program multiplies at once (the tensor-core M; more rows run as
# further programs over the same, then L2-resident, markov_w2 range).
RB = 16
# Sampled rows (requests x draft steps) up to which the Gumbel noise of all the
# steps is computed ahead, up to its last log, beside the lm_head
# (``_markov_noise_kernel``): the step kernels then read it instead of hashing
# [RB, VT] tiles whose rows are mostly padding (one request at c1: 16x the needed
# hashes and logs; GB300 ncu of a warm step: 41K cycles at 0.65 issued warps per
# scheduler, L2 at 17 %). They keep the last log, so that the keys round as in
# ``gumbel_noised_argmax`` (bit-equal; a fully precomputed noise is 1 ulp off on
# about a fifth of the keys). R1 k=4 graph with the noise kernel, us: 94 -> 82.
NOISE_ROWS = 32
NOISE_BLOCK = 1024


class FusedMarkov:
    """The fused Markov steps of one speculator (scratch sized for its largest
    batch, allocated once so captured graphs keep their addresses)."""

    def __init__(self, vocab, rank, max_rows, device, use_fp64):
        self.vocab, self.rank, self.use_fp64 = vocab, rank, use_fp64
        self.vb = VB
        self.nb = triton.cdiv(vocab, self.vb)
        self.nb_pow2 = triton.next_power_of_2(self.nb)
        dt = torch.float64 if use_fp64 else torch.float32
        self.bufs = (
            torch.empty(max_rows, self.nb, dtype=dt, device=device),
            torch.empty(max_rows, self.nb, dtype=torch.int64, device=device),
        )
        self.prev = torch.zeros(max_rows, dtype=torch.int64, device=device)
        self.max_rows = max_rows
        self.device = device
        self.noise = None  # [NOISE_ROWS * V] FP32, at the first noise launch
        self.stream = None
        # Watermarked steps: the skip mask and step-major request indices.
        self.skip = None
        self.idx_steps = None
        self.step_ids = None

    def noise_rows(self, num_reqs, n_spec):
        """Whether this batch's Gumbel noise is precomputed (FP32 noise, at most
        `NOISE_ROWS` sampled rows)."""
        return not self.use_fp64 and 1 <= num_reqs * n_spec <= NOISE_ROWS

    def fork_noise(self, spec, num_reqs, n_spec):
        """Launch this draft step's Gumbel noise on a side stream (it depends only
        on the seeds, the positions and the token ids, not on any logits), so it
        runs beside the lm_head; `join` before the steps read it."""
        if self.noise is None:
            self.noise = torch.empty(
                NOISE_ROWS * self.vocab, dtype=torch.float32, device=self.device
            )
            self.stream = torch.cuda.Stream(device=self.device)
        assert self.stream is not None
        main = torch.cuda.current_stream(self.device)
        assert self.stream is not None
        self.stream.wait_stream(main)
        noise = self.noise[: num_reqs * n_spec * self.vocab].view(
            num_reqs, n_spec, self.vocab
        )
        idx_map = spec.sample_idx_mapping[: num_reqs * n_spec].view(num_reqs, n_spec)
        sample_pos = spec.sample_pos[: num_reqs * n_spec].view(num_reqs, n_spec)
        with torch.cuda.stream(self.stream):
            grid = (triton.cdiv(self.vocab, NOISE_BLOCK), num_reqs * n_spec)
            _markov_noise_kernel[grid](
                noise,
                noise.stride(0),
                noise.stride(1),
                idx_map,
                idx_map.stride(0),
                sample_pos,
                sample_pos.stride(0),
                spec.seeds,
                self.vocab,
                K=n_spec,
                BLOCK=NOISE_BLOCK,
                SALT=_DRAFT_NOISE_SALT,
                num_warps=4,
            )
        return noise

    def join(self):
        torch.cuda.current_stream(self.device).wait_stream(self.stream)

    def run(self, spec, num_reqs, base_logits, w1, w2, noise=None):
        """`base_logits`: [num_reqs, k, V]; writes the draft logits cache and
        `spec.draft_tokens[:num_reqs]`. `noise`: `fork_noise`'s (joined), or
        None to hash the noise in the steps. With a draft watermarker, the steps
        sample as `DraftWatermarker.sample` and update its context state."""
        n_spec = base_logits.shape[1]
        use_noise = noise is not None
        if noise is None:
            noise = self.prev  # unused pointer (NOISE=False)
            noise_strides = (0, 0)
        else:
            noise_strides = (noise.stride(0), noise.stride(1))
        rb = RB
        grid = (triton.cdiv(num_reqs, rb), self.nb)
        idx_map = spec.sample_idx_mapping[: num_reqs * n_spec].view(num_reqs, n_spec)
        sample_pos = spec.sample_pos[: num_reqs * n_spec].view(num_reqs, n_spec)
        cache = spec.draft_logits.values
        tokens = spec.draft_tokens
        dw = spec.draft_watermarker
        wm = dw is not None
        if wm:
            state = dw.state
            ctx = state.contexts
            ctx_w = ctx.shape[-1]
            key = dw.watermarker.prf.key
            wm_args = (
                ctx,
                ctx.stride(0),
                self._skip_mask(),
                key & _UINT32_MASK_VALUE,
                key >> 32,
            )
            idx_steps, step_ids = self._step_major(idx_map, n_spec, num_reqs)
            dedup = state.deduplicate_contexts != "none"
            all_ids = state.all_token_ids

            def finish(step):
                # draft_philox_gumbel_sample's finish_step: sample step `step`
                # (writes draft_tokens[:, step], shifts the contexts), then the
                # next step's skip mask (watermarking off, temperature 0, or a
                # context deduplicated against history and earlier drafts).
                nxt = min(step + 1, n_spec - 1)
                out_max, out_arg = self.bufs
                _draft_step_kernel[(num_reqs,)](
                    tokens,
                    tokens.stride(0),
                    step,
                    out_arg,
                    out_max,
                    self.nb,
                    ctx,
                    ctx.stride(0),
                    wm_args[2],
                    idx_steps[nxt],
                    step_ids[nxt],
                    spec.temperature,
                    state.enabled,
                    all_ids,
                    0 if all_ids is None else all_ids.stride(0),
                    state.prompt_lens,
                    state.total_lens,
                    state.prior_contexts,
                    state.prior_contexts.stride(0),
                    state.prior_contexts.stride(1),
                    CONTEXT_WIDTH=ctx_w,
                    NUM_SPECULATIVE_STEPS=state.prior_contexts.shape[1],
                    MAX_HISTORY=state.deduplicate_contexts_max_history or 0,
                    INCLUDE_PROMPT=state.deduplicate_contexts == "all",
                    DEDUPLICATE=dedup,
                    SAMPLE=step >= 0,
                    PREPARE_NEXT=step + 1 < n_spec,
                    BLOCKS_POW2=triton.next_power_of_2(max(self.nb, ctx_w)),
                )

            finish(-1)
        else:
            ctx_w = 4
            wm_args = (self.prev, 0, self.prev, 0, 0)  # unused (WM=False)
        for step in range(n_spec):
            out_max, out_arg = self.bufs
            if wm and step > 0:
                prev, prev_stride = tokens[:, step - 1], tokens.stride(0)
            else:
                prev, prev_stride = self.prev, 1
            _markov_step_kernel[grid](
                prev,
                prev_stride,
                spec.input_buffers.input_ids,
                spec._anchor_idx,
                w1,
                w2,
                base_logits[:, step],
                base_logits.stride(0),
                cache,
                cache.stride(0),
                cache.stride(1),
                spec.draft_logits.row_mapping,
                idx_map,
                idx_map.stride(0),
                sample_pos,
                sample_pos.stride(0),
                spec.temperature,
                spec.seeds,
                out_max,
                out_arg,
                noise,
                *noise_strides,
                *wm_args,
                num_reqs,
                self.vocab,
                self.nb,
                STEP=step,
                RANK=self.rank,
                VB=self.vb,
                VT=VT,
                RB=rb,
                USE_FP64=self.use_fp64,
                SALT=_DRAFT_NOISE_SALT,
                NOISE=use_noise,
                WM=wm,
                CTX_W=ctx_w,
                num_warps=4,
                num_stages=2,
            )
            if wm:
                finish(step)
                continue
            _markov_select_kernel[(num_reqs,)](
                out_max,
                out_arg,
                self.prev,
                tokens,
                tokens.stride(0),
                num_reqs,
                self.nb,
                STEP=step,
                NB_POW2=self.nb_pow2,
            )

    def _skip_mask(self):
        if self.skip is None:
            self.skip = torch.zeros(self.max_rows, dtype=torch.bool, device=self.device)
        return self.skip

    def _step_major(self, idx_map, n_spec, num_reqs):
        """Step-major request indices and draft-step ids of the rows (the select
        launch reads the next step's as contiguous per-row arrays)."""
        if self.idx_steps is None or self.idx_steps.shape[0] < n_spec:
            self.idx_steps = torch.empty(
                n_spec, self.max_rows, dtype=idx_map.dtype, device=self.device
            )
            self.step_ids = (
                torch.arange(n_spec, dtype=torch.int64, device=self.device)[:, None]
                .expand(n_spec, self.max_rows)
                .contiguous()
            )
        idx_steps = self.idx_steps[:n_spec, :num_reqs]
        idx_steps.copy_(idx_map.t())
        return idx_steps, self.step_ids


def why_not(spec, model, num_reqs):
    """Why this draft step takes vLLM's loop, or None when the fused launches
    compute the same sampling."""
    head = model.model.markov_head
    if spec.draft_logits is None:
        return "greedy drafts"
    if spec.draft_watermarker is not None:
        why = _why_not_watermark(spec.draft_watermarker)
        if why is not None:
            return why
    if spec._d2t_scatter_index is not None:
        return "a reduced draft vocabulary"
    if spec.use_confidence_head:
        return "the confidence head"
    if spec.acceptance_estimator is not None:
        return "the acceptance estimator"
    if hasattr(model, "apply_output_logit_transform"):
        return "an output logit transform"
    lp = model.logits_processor
    if lp.scale != 1.0 or lp.soft_cap is not None:
        return "scaled logits"
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        return "Markov weights not bf16"
    rank = w1.shape[1]
    if w2.shape[1] != rank or rank % 16 or rank & (rank - 1) or rank > 512:
        return f"Markov rank {rank}"
    if not (w1.is_contiguous() and w2.is_contiguous()):
        return "Markov weight layout"
    if head.markov_w2.quant_method.__class__.__name__ != "UnquantizedEmbeddingMethod":
        return "a quantized Markov head"
    if num_reqs < 1:
        return "no requests"
    return None


def _why_not_watermark(dw):
    """Why the fused launches cannot sample as this draft watermarker, or None."""
    from vllm.v1.watermarking.gumbel import GumbelWatermarker
    from vllm.v1.watermarking.prfs import PhiloxPRF

    if not _FUSED_WATERMARK:
        return "a draft watermarker (VLLM_DSPARK_FUSED_WATERMARK=0)"
    wmk = dw.watermarker
    if type(wmk) is not GumbelWatermarker or type(wmk.prf) is not PhiloxPRF:
        return f"a draft watermarker ({type(wmk).__name__}, not Philox Gumbel)"
    state = dw.state
    if state.contexts.stride(-1) != 1 or state.contexts.dtype != torch.int64:
        return "a draft watermarker (context layout)"
    if state.deduplicate_contexts != "none" and (
        state.all_token_ids is None or state.total_lens is None
    ):
        return "a draft watermarker (no token history)"
    return None


_FUSED: dict = {}


def sample_sequential(spec, model, num_reqs: int, head_hidden: torch.Tensor) -> bool:
    """`DSparkSpeculator._sample_sequential` with the fused launches. Returns
    False, having done nothing, when this step takes vLLM's loop."""
    why = why_not(spec, model, num_reqs)
    if why is not None:
        logger.info_once("DSpark fused Markov sampling off: %s", why)
        return False
    n_spec = spec.num_speculative_steps
    num_sample = num_reqs * n_spec
    head = model.model.markov_head
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    sharded = _sharded(spec, model, w2, head_hidden.device)
    if sharded is not None and sharded.serves(spec, num_reqs, n_spec):
        sample_hidden = head_hidden[spec.sample_indices[:num_sample]]
        local = sharded.local_logits(model, sample_hidden)
        if local.shape[-1] == sharded.vs:
            noise = sharded.fork_noise(spec, num_reqs, n_spec)
            if noise is not None:
                sharded.join()
            sharded.run(spec, num_reqs, local, w1, w2, noise)
            return True
        sharded.disable(f"lm_head shard width {local.shape[-1]}")
    fused = _fused(spec, w1, w2, head_hidden.device)
    noise = None
    # The precomputed noise is the unwatermarked draws' (murmur3); a watermarked
    # step hashes the few rows its skip mask sends there in the steps.
    if spec.draft_watermarker is None and fused.noise_rows(num_reqs, n_spec):
        noise = fused.fork_noise(spec, num_reqs, n_spec)
    sample_hidden = head_hidden[spec.sample_indices[:num_sample]]
    base_logits = model.compute_draft_logits(sample_hidden)
    if noise is not None:
        fused.join()
    cache = spec.draft_logits.values
    vocab = base_logits.shape[-1]
    if (
        base_logits.dtype not in (torch.bfloat16, torch.float32)
        or base_logits.dtype != cache.dtype
        or base_logits.stride(-1) != 1
        or w2.shape[0] != vocab
        or cache.shape[-1] < vocab
    ):
        logger.info_once(
            "DSpark fused Markov sampling off: %s base logits, %s cache",
            base_logits.dtype,
            cache.dtype,
        )
        return _loop_rest(spec, model, num_reqs, base_logits)
    fused.run(spec, num_reqs, base_logits.view(num_reqs, n_spec, vocab), w1, w2, noise)
    if spec.draft_watermarker is not None:
        logger.info_once("DSpark fused Markov sampling: watermarked draft steps")
    return True


def _fused(spec, w1, w2, device):
    """The speculator's FusedMarkov (markov_w2's vocabulary; `sample_sequential`
    checks it against the base logits')."""
    vocab, rank = w2.shape[0], w1.shape[1]
    key = (device, vocab, rank, bool(spec.use_fp64_gumbel))
    fused = _FUSED.get(key)
    if fused is None or fused.max_rows < spec.max_num_reqs:
        fused = FusedMarkov(vocab, rank, spec.max_num_reqs, device, key[-1])
        _FUSED[key] = fused
        logger.info_once(
            "DSpark fused Markov sampling: vocabulary %d, rank %d, %d programs",
            vocab,
            rank,
            fused.nb,
        )
    return fused


def _loop_rest(spec, model, num_reqs, base_logits) -> bool:
    """The loop of vLLM from its base logits on (base logits computed once)."""
    n_spec = spec.num_speculative_steps
    num_sample = num_reqs * n_spec
    base_logits = base_logits.view(num_reqs, n_spec, -1)
    idx_map = spec.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
    sample_pos = spec.sample_pos[:num_sample].view(num_reqs, n_spec)
    prev = spec.input_buffers.input_ids[spec._anchor_idx[:num_reqs]]
    for i in range(n_spec):
        bias = model.markov_bias(model.markov_embed(prev))
        draft = spec._sample_logits(
            base_logits[:, i] + bias, idx_map[:, i], sample_pos[:, i], i
        )
        spec.draft_tokens[:num_reqs, i] = draft
        prev = draft
    return True


# --------------------------------------------------------------------------------
# Vocabulary-sharded steps (TP ranks)
# --------------------------------------------------------------------------------
@triton.jit
def _markov_noise_shard_kernel(
    noise_ptr,  # [rows_cap, k, V / TP] FP32: this rank's vocabulary range
    noise_stride0,
    noise_stride1,
    idx_map_ptr,
    idx_stride,
    pos_ptr,
    pos_stride,
    seeds_ptr,
    vocab,  # the range's length
    voff,  # the range's first token id
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    SALT: tl.constexpr,
):
    # ``_markov_noise_kernel`` over [voff, voff + vocab): hashed with the global id.
    v = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    flat = tl.program_id(1)
    row = (flat // K).to(tl.int64)
    step = flat % K
    req = tl.load(idx_map_ptr + row * idx_stride + step).to(tl.int64)
    seed = spec_step_seed(tl.load(seeds_ptr + req, mask=req >= 0, other=0), step)
    pos = tl.load(pos_ptr + row * pos_stride + step) - 1
    pos = pos.to(tl.int64) + SALT
    arg = _gumbel_log_arg32(seed, pos, v + voff)
    tl.store(
        noise_ptr + row * noise_stride0 + step * noise_stride1 + v, arg, mask=v < vocab
    )


@triton.jit
def _markov_shard_step_kernel(
    prev_tok_ptr,
    input_ids_ptr,
    anchor_idx_ptr,
    w1_ptr,  # markov_w1 [V1, RANK]
    w2_ptr,  # this rank's markov_w2 rows [V / TP, RANK]
    base_ptr,  # this step's local base logits of row r at r * base_stride + v
    base_stride,
    out_ptr,  # local final logits [rows, k, V / TP]
    out_stride0,
    out_stride1,
    idx_map_ptr,
    idx_stride,
    pos_ptr,
    pos_stride,
    temp_ptr,
    seeds_ptr,
    out_max_ptr,
    out_arg_ptr,
    noise_ptr,  # [rows_cap, k, V / TP] FP32 (``_markov_noise_shard_kernel``)
    noise_stride0,
    noise_stride1,
    num_rows,
    vocab,  # the range's length
    NB,
    voff,  # the range's first token id
    STEP: tl.constexpr,
    RANK: tl.constexpr,
    VB: tl.constexpr,
    VT: tl.constexpr,
    RB: tl.constexpr,
    SALT: tl.constexpr,
    NOISE: tl.constexpr,
):
    # ``_markov_step_kernel`` (FP32 keys) over the rank's range: the same bias, add,
    # rounding and key per token; the logits go to the local buffer (gathered into
    # the cache after the last step) and the maxima carry global token ids.
    pid = tl.program_id(1)
    rows = tl.program_id(0) * RB + tl.arange(0, RB)
    rmask = rows < num_rows
    rows64 = rows.to(tl.int64)
    if STEP == 0:
        anchor = tl.load(anchor_idx_ptr + rows, mask=rmask, other=0)
        prev = tl.load(input_ids_ptr + anchor, mask=rmask, other=0).to(tl.int64)
    else:
        prev = tl.load(prev_tok_ptr + rows64, mask=rmask, other=0)
    k = tl.arange(0, RANK)
    emb = tl.load(
        w1_ptr + prev[:, None] * RANK + k[None, :], mask=rmask[:, None], other=0.0
    )
    req = tl.load(idx_map_ptr + rows64 * idx_stride + STEP, mask=rmask, other=-1)
    req = req.to(tl.int64)
    valid = req >= 0
    temp = tl.load(temp_ptr + req, mask=valid, other=0.0).to(tl.float32)
    seed = spec_step_seed(tl.load(seeds_ptr + req, mask=valid, other=0), STEP)
    pos = tl.load(pos_ptr + rows64 * pos_stride + STEP, mask=rmask, other=1) - 1
    pos = pos.to(tl.int64) + SALT

    best_val = tl.full([RB], float("-inf"), tl.float32)
    best_idx = tl.zeros([RB], tl.int64)
    v0 = pid * VB
    for t in range(0, VB, VT):
        v = v0 + t + tl.arange(0, VT)
        vmask = v < vocab
        w = tl.load(
            w2_ptr + v[:, None].to(tl.int64) * RANK + k[None, :],
            mask=vmask[:, None],
            other=0.0,
            eviction_policy="evict_last",
        )
        acc = tl.dot(emb, tl.trans(w))
        bmask = rmask[:, None] & vmask[None, :]
        base = tl.load(
            base_ptr + rows64[:, None] * base_stride + v[None, :],
            mask=bmask,
            other=0.0,
            eviction_policy="evict_first",
        )
        dt = base.dtype
        logits = _add_rn(base.to(tl.float32), acc.to(dt).to(tl.float32)).to(dt)
        tl.store(
            out_ptr + rows64[:, None] * out_stride0 + STEP * out_stride1 + v[None, :],
            logits,
            mask=bmask,
        )
        if NOISE:
            noisy = temp[:, None] != 0.0
            arg = tl.load(
                noise_ptr
                + rows64[:, None] * noise_stride0
                + STEP * noise_stride1
                + v[None, :],
                mask=bmask & noisy,
                other=1.0,
            )
            lf = logits.to(tl.float32)
            lf = tl.where(noisy, lf / temp[:, None], lf)
            x = tl.where(noisy, lf + -tl.log(arg), lf)
        else:
            x = _gumbel_key(
                logits.to(tl.float32),
                temp[:, None],
                seed[:, None],
                pos[:, None],
                (v + voff)[None, :],
                False,
            )
        x = tl.where(vmask[None, :], x, float("-inf"))
        bv, bi = tl.max(
            x, axis=1, return_indices=True, return_indices_tie_break_left=True
        )
        take = bv > best_val
        best_val = tl.where(take, bv, best_val)
        best_idx = tl.where(take, (voff + v0 + t + bi).to(tl.int64), best_idx)
    tl.store(out_max_ptr + rows64 * NB + pid, best_val, mask=rmask)
    tl.store(out_arg_ptr + rows64 * NB + pid, best_idx, mask=rmask)


@triton.jit
def _markov_local_select_kernel(
    max_ptr, arg_ptr, packed_ptr, NB, NB_POW2: tl.constexpr
):
    # Row r's first largest per-program maximum on this rank -> (key bits, token).
    r = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, NB_POW2)
    m = tl.load(max_ptr + r * NB + j, mask=j < NB, other=float("-inf"))
    best = tl.argmax(m, axis=0, tie_break_left=True)
    key = tl.load(max_ptr + r * NB + best)
    tok = tl.load(arg_ptr + r * NB + best)
    tl.store(packed_ptr + r * 4, key.to(tl.int32, bitcast=True))
    tl.store(packed_ptr + r * 4 + 1, tok.to(tl.int32))


@triton.jit
def _markov_global_select_kernel(
    gathered_ptr,  # [rows, TP * 4] int32: every rank's (key bits, token, 0, 0)
    gathered_stride,
    prev_tok_ptr,
    tokens_ptr,
    tokens_stride,
    W: tl.constexpr,
    W_POW2: tl.constexpr,
    STEP: tl.constexpr,
):
    # The first largest key over the ranks (rank order is token order): the step's
    # token, as the stock select's first of the largest per-program maxima.
    r = tl.program_id(0).to(tl.int64)
    w = tl.arange(0, W_POW2)
    bits = tl.load(gathered_ptr + r * gathered_stride + w * 4, mask=w < W, other=0)
    m = bits.to(tl.float32, bitcast=True)
    m = tl.where(w < W, m, float("-inf"))
    best = tl.argmax(m, axis=0, tie_break_left=True)
    tok = tl.load(gathered_ptr + r * gathered_stride + best * 4 + 1).to(tl.int64)
    tl.store(prev_tok_ptr + r, tok)
    tl.store(tokens_ptr + r * tokens_stride + STEP, tok)


@triton.jit
def _markov_cache_scatter_kernel(
    src_ptr,  # [rows * k, V] gathered final logits
    src_stride,
    cache_ptr,
    cache_stride0,
    cache_stride1,
    row_map_ptr,
    idx_map_ptr,
    idx_stride,
    vocab,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # The stock step kernel's cache store, from the gathered logits: row (r, step)
    # into the request's cache row, nothing for a row without one.
    flat = tl.program_id(0)
    r = (flat // K).to(tl.int64)
    step = flat % K
    req = tl.load(idx_map_ptr + r * idx_stride + step).to(tl.int64)
    crow = draft_logits_row(req, row_map_ptr)
    ok = (req >= 0) & (crow >= 0)
    v = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = (v < vocab) & ok
    x = tl.load(src_ptr + flat.to(tl.int64) * src_stride + v, mask=m)
    tl.store(cache_ptr + crow * cache_stride0 + step * cache_stride1 + v, x, mask=m)


SCATTER_BLOCK = 2048
SHARD_VB = 64


class ShardedMarkov:
    """The vocabulary-sharded fused Markov steps of one speculator over the
    drafter's TP mailboxes (`comm.DrafterComm`). Built eagerly (collective: two
    small Lamport mailboxes) at the first draft outside a graph capture."""

    def __init__(self, comm, vocab, max_rows, device):
        from .comm import PAIR_SENT, ROWS_CAP, LamportRows, compile_gather

        self.comm, self.tp, self.rank = comm, comm.tp, comm.rank
        self.vocab, self.vs = vocab, vocab // comm.tp
        self.voff = self.rank * self.vs
        # More, smaller programs over the 1 / TP range (64 entries each: the launch
        # sweep's fastest; the per-entry math and the first-max order do not change).
        self.vb = SHARD_VB
        self.nb = triton.cdiv(self.vs, self.vb)
        self.nb_pow2 = triton.next_power_of_2(self.nb)
        # Requests per call (the per-request scratch) and sampled rows (R * k: the
        # logits gather's mailbox rows).
        self.max_rows = min(max_rows, ROWS_CAP)
        self.rows_cap = ROWS_CAP
        self.calls = 0
        self.off = False
        self.device = device
        rows = self.max_rows
        self.out_max = torch.empty(rows, self.nb, dtype=torch.float32, device=device)
        self.out_arg = torch.empty(rows, self.nb, dtype=torch.int64, device=device)
        self.prev = torch.zeros(rows, dtype=torch.int64, device=device)
        self.packed = torch.zeros(rows, 4, dtype=torch.int32, device=device)
        self.gathered = torch.empty(rows, 4 * self.tp, dtype=torch.int32, device=device)
        self.boxes = [
            LamportRows(comm.group, device, (ROWS_CAP, 4 * self.tp), PAIR_SENT)
            for _ in range(2)
        ]
        self.exchange = compile_gather(
            self.tp, 4, ROWS_CAP, PAIR_SENT, True, True, device
        )
        self.noise = None
        self.stream = None
        torch.accelerator.synchronize(device)
        torch.distributed.barrier(group=comm.group)

    def serves(self, spec, num_reqs, n_spec):
        if self.off:
            return False
        rows = num_reqs * n_spec
        cache = spec.draft_logits.values
        return (
            1 <= num_reqs <= self.max_rows
            and rows <= self.rows_cap
            and cache.dtype == torch.bfloat16
            and cache.shape[-1] >= self.vocab
        )

    def fork_noise(self, spec, num_reqs, n_spec):
        """This rank's range of the step noise on a side stream (`fork_noise`),
        or None when the steps hash it (more than `NOISE_ROWS` sampled rows)."""
        if not 1 <= num_reqs * n_spec <= NOISE_ROWS:
            return None
        if self.noise is None:
            self.noise = torch.empty(
                NOISE_ROWS * self.vs, dtype=torch.float32, device=self.device
            )
            self.stream = torch.cuda.Stream(device=self.device)
        assert self.stream is not None
        main = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(main)
        noise = self.noise[: num_reqs * n_spec * self.vs].view(
            num_reqs, n_spec, self.vs
        )
        idx_map = spec.sample_idx_mapping[: num_reqs * n_spec].view(num_reqs, n_spec)
        sample_pos = spec.sample_pos[: num_reqs * n_spec].view(num_reqs, n_spec)
        with torch.cuda.stream(self.stream):
            grid = (triton.cdiv(self.vs, NOISE_BLOCK), num_reqs * n_spec)
            _markov_noise_shard_kernel[grid](
                noise,
                noise.stride(0),
                noise.stride(1),
                idx_map,
                idx_map.stride(0),
                sample_pos,
                sample_pos.stride(0),
                spec.seeds,
                self.vs,
                self.voff,
                K=n_spec,
                BLOCK=NOISE_BLOCK,
                SALT=_DRAFT_NOISE_SALT,
                num_warps=4,
            )
        return noise

    def join(self):
        torch.cuda.current_stream(self.device).wait_stream(self.stream)

    def local_logits(self, model, hidden):
        """The lm_head shard's base logits [M, V / TP] (`draft_logits` without its
        vocabulary gather)."""
        cached = getattr(model, "_draft_lm_head_gemm", None)
        gemm = cached[1] if cached is not None else None
        x = hidden.contiguous()
        if gemm is not None:
            out = torch.empty(x.shape[0], gemm.n, dtype=x.dtype, device=x.device)
            gemm.run(x, out)
            return out
        return model.logits_processor._apply_head(model.lm_head, x, None)

    def disable(self, reason):
        logger.info_once("DSpark Markov sampling stays replicated: %s", reason)
        self.off = True

    def run(self, spec, num_reqs, local, w1, w2, noise):
        n_spec = local.shape[0] // num_reqs
        vs = self.vs
        self.calls += 1
        base = local.view(num_reqs, n_spec, vs)
        final = torch.empty_like(local)
        out = final.view(num_reqs, n_spec, vs)
        if noise is None:
            noise_t, ns = self.prev, (0, 0)
        else:
            noise_t, ns = noise, (noise.stride(0), noise.stride(1))
        w2s = w2[self.voff : self.voff + vs]
        idx_map = spec.sample_idx_mapping[: num_reqs * n_spec].view(num_reqs, n_spec)
        sample_pos = spec.sample_pos[: num_reqs * n_spec].view(num_reqs, n_spec)
        tokens = spec.draft_tokens
        grid = (triton.cdiv(num_reqs, RB), self.nb)
        packed = self.packed[:num_reqs]
        gathered = self.gathered[:num_reqs]
        for step in range(n_spec):
            _markov_shard_step_kernel[grid](
                self.prev,
                spec.input_buffers.input_ids,
                spec._anchor_idx,
                w1,
                w2s,
                base[:, step],
                base.stride(0),
                out,
                out.stride(0),
                out.stride(1),
                idx_map,
                idx_map.stride(0),
                sample_pos,
                sample_pos.stride(0),
                spec.temperature,
                spec.seeds,
                self.out_max,
                self.out_arg,
                noise_t,
                *ns,
                num_reqs,
                vs,
                self.nb,
                self.voff,
                STEP=step,
                RANK=w2.shape[1],
                VB=self.vb,
                VT=VT,
                RB=RB,
                SALT=_DRAFT_NOISE_SALT,
                NOISE=noise is not None,
                num_warps=4,
                num_stages=2,
            )
            _markov_local_select_kernel[(num_reqs,)](
                self.out_max, self.out_arg, packed, self.nb, NB_POW2=self.nb_pow2
            )
            box, mc = self.boxes[step % 2].view()
            self.exchange(packed, gathered, box, mc, self.rank, 1)
            _markov_global_select_kernel[(num_reqs,)](
                gathered,
                gathered.stride(0),
                self.prev,
                tokens,
                tokens.stride(0),
                W=self.tp,
                W_POW2=triton.next_power_of_2(self.tp),
                STEP=step,
            )
        full = self.comm.gather_logits(final)
        cache = spec.draft_logits.values
        _markov_cache_scatter_kernel[
            (num_reqs * n_spec, triton.cdiv(self.vocab, SCATTER_BLOCK))
        ](
            full,
            full.stride(0),
            cache,
            cache.stride(0),
            cache.stride(1),
            spec.draft_logits.row_mapping,
            idx_map,
            idx_map.stride(0),
            self.vocab,
            K=n_spec,
            BLOCK=SCATTER_BLOCK,
            num_warps=4,
        )


_SHARDED: dict = {}


def _sharded(spec, model, w2, device):
    """The speculator's ShardedMarkov, or None when the sampling stays replicated:
    no drafter mailboxes (TP 1, no multicast), a head other than the plain BF16
    vocab-parallel one, a padded or uneven vocabulary, FP64 Gumbel keys, or a first
    use under a graph capture (the mailboxes are built eagerly)."""
    import os

    if os.environ.get("VLLM_K3_SHARDED_MARKOV", "1") == "0":
        return None
    comm = getattr(model, "_drafter_comm", None)
    if comm is None:
        logger.info_once(
            "DSpark Markov sampling stays replicated: no drafter mailboxes"
        )
        return None
    vocab = w2.shape[0]
    lp, head = model.logits_processor, model.lm_head
    checks = (
        ("no drafter mailboxes", comm is None),
        ("no logits mailbox", comm is not None and comm.logits is None),
        ("TP 1", comm is not None and comm.tp <= 1),
        ("FP64 Gumbel keys", bool(spec.use_fp64_gumbel)),
        ("uneven vocabulary", comm is not None and vocab % comm.tp != 0),
        ("vocab shard", comm is not None and vocab // comm.tp != comm.vocab_shard),
        ("padded vocabulary", lp.org_vocab_size != vocab),
        ("lm_head TP", comm is not None and getattr(head, "tp_size", 1) != comm.tp),
        ("logits as input", bool(lp.logits_as_input)),
        ("head dtype", getattr(lp, "head_dtype", None) not in (None, torch.bfloat16)),
        ("head weight dtype", head.weight.dtype != torch.bfloat16),
    )
    for reason, failed in checks:
        if failed:
            logger.info_once("DSpark Markov sampling stays replicated: %s", reason)
            return None
    cached = getattr(model, "_draft_lm_head_gemm", None)
    if cached is None or cached[0] is not head.weight:
        # draft_logits' choice: DraftGemm for a plain BF16 head, else the head's GEMM.
        from .linears import DraftGemm

        plain = (
            type(head.quant_method).__name__ == "UnquantizedEmbeddingMethod"
            and head.weight.dim() == 2
        )
        model._draft_lm_head_gemm = (
            head.weight,
            DraftGemm(head.weight) if plain else None,
        )
    key = (device, vocab, comm.tp, comm.rank)
    sharded = _SHARDED.get(key)
    if sharded is None:
        if torch.cuda.is_current_stream_capturing():
            logger.info_once(
                "DSpark Markov sampling stays replicated: first use in a capture"
            )
            return None
        sharded = ShardedMarkov(comm, vocab, spec.max_num_reqs, device)
        _SHARDED[key] = sharded
        logger.info_once(
            "DSpark Markov sampling sharded over %d ranks (%d tokens each)",
            comm.tp,
            sharded.vs,
        )
    return sharded
