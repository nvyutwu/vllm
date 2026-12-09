# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncsByType
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.attention.backends.mamba2_attn import (
    Mamba2AttentionMetadata,
    Mamba2AttentionMetadataBuilder,
)
from vllm.v1.attention.backends.short_conv_attn import (
    PleShortConvAttentionMetadataBuilder,
    ShortConvAttentionMetadataBuilder,
)
from vllm.v1.core.block_pool import (
    RHDIAG_LIFECYCLE,
    RHDIAG_STATE_FINITE,
    RHDIAG_WSTEP,
    rhdiag_emit,
    rhdiag_layer_tensors,
    rhdiag_log_this_rank,
    rhdiag_rank,
    rhdiag_sync_ok,
)
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.attn_utils import build_attn_metadata
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState
from vllm.v1.worker.mamba_utils import (
    MambaSpecDecodeGPUContext,
    get_mamba_groups,
    preprocess_mamba_align_fused_kernel,
    validate_mamba_state_copy_funcs,
)
from vllm.v1.worker.replayssm_utils import assign_replayssm_decode_planners
from vllm.v1.worker.utils import AttentionGroup


@dataclass
class MambaHybridAttnMetadata(ModelSpecificAttnMetadata):
    is_prefilling: torch.Tensor
    num_accepted_tokens: torch.Tensor | None = None
    num_decode_draft_tokens_cpu: torch.Tensor | None = None

    def get_extra_common_attn_kwargs(
        self, kv_cache_group_id: int, num_reqs: int
    ) -> dict[str, Any]:
        return {"is_prefilling": self.is_prefilling[:num_reqs]}

    def get_extra_attn_kwargs(
        self, attn_metadata_builder: Any, num_reqs: int
    ) -> dict[str, Any]:
        if not isinstance(
            attn_metadata_builder,
            (
                Mamba2AttentionMetadataBuilder,
                GDNAttentionMetadataBuilder,
                ShortConvAttentionMetadataBuilder,
                PleShortConvAttentionMetadataBuilder,
            ),
        ):
            return {}
        return {
            "num_accepted_tokens": None
            if self.num_accepted_tokens is None
            else self.num_accepted_tokens[:num_reqs],
            "num_decode_draft_tokens_cpu": None
            if self.num_decode_draft_tokens_cpu is None
            else self.num_decode_draft_tokens_cpu[:num_reqs],
        }


class MambaHybridModelState(DefaultModelState):
    """Model state for hybrid attention + Mamba / linear-attention models."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self.cache_config = vllm_config.cache_config
        self.num_accepted_tokens_gpu = torch.ones(
            self.max_num_reqs, dtype=torch.int32, device=self.device
        )
        self._replayssm_query_start_loc: torch.Tensor | None = None
        # Pre-copy prefix-cache state (V2). The migration of each request's
        # mamba state across block boundaries runs as a fused GPU kernel reusing
        # the postprocess copy machinery, so the per-step src columns and the
        # running state_idx are kept GPU-resident.
        self.prefix_caching = self.cache_config.enable_prefix_caching
        self._mamba_num_accepted_tokens_batch = (
            torch.ones(self.max_num_reqs, dtype=torch.int32, device=self.device)
            if self.prefix_caching and vllm_config.num_speculative_tokens > 0
            else None
        )
        self._use_replayssm_trackers = vllm_config.use_replayssm_trackers
        if self._use_replayssm_trackers:
            self._is_prefilling_gpu = torch.zeros(
                self.max_num_reqs, dtype=torch.bool, device=self.device
            )
        self.recoverssm = (
            RecoverSSMState() if self.cache_config.use_kda_recoverssm else None
        )
        if self.prefix_caching or self._use_replayssm_trackers:
            self._mamba_ctx: MambaSpecDecodeGPUContext | None = None
            self._mamba_state_copy_funcs: MambaStateCopyFuncsByType | None = None
        if self.prefix_caching:
            self._mamba_state_idx_gpu = torch.zeros(
                self.max_num_reqs, dtype=torch.int32, device=self.device
            )
            self._mamba_src_col_gpu = torch.full(
                (self.max_num_reqs,), -1, dtype=torch.int32, device=self.device
            )
            self._mamba_src_off_gpu = torch.zeros(
                self.max_num_reqs, dtype=torch.int32, device=self.device
            )
        # RH_DIAG_LIFECYCLE / RH_DIAG_STATE_FINITE bookkeeping (rank 0 only
        # unless RH_DIAG_ALL_RANKS).
        self._rhdiag_on = bool(
            (RHDIAG_LIFECYCLE or RHDIAG_STATE_FINITE) and self.prefix_caching
        )
        self._rhdiag_rank_checked = False
        self._rhdiag_want_snapshot = False
        self._rhdiag_pending: list[Any] = []
        # req_id -> last logged (col, src_col, phys...) tuple
        self._rhdiag_last: dict[str, Any] = {}
        self._rhdiag_state_bad: set[str] = set()
        self._rhdiag_state_tensors: list[Any] | None = None
        self._rhdiag_kv_cache_config: KVCacheConfig | None = None

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        # Must reset the speculative acceptance count in this idx which could be stale.
        self.num_accepted_tokens_gpu[req_index].fill_(1)
        if self.prefix_caching:
            # Seed the running state block from the resumed/prefilled position.
            # The column is in mamba blocks. cache_config.block_size is the
            # min over prefix-cacheable groups, so a drafter group with its own
            # smaller block (e.g. DFlash) pulls it below mamba_block_size.
            mamba_block_size = self.cache_config.mamba_block_size
            assert mamba_block_size is not None
            self._mamba_state_idx_gpu[req_index].fill_(
                (new_req_data.num_computed_tokens - 1) // mamba_block_size
            )

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        if self.cache_config.use_replayssm:
            assign_replayssm_decode_planners(
                kv_cache_config,
                self.vllm_config.compilation_config.static_forward_context,
            )
        if not (self.prefix_caching or self._use_replayssm_trackers):
            return
        self._rhdiag_kv_cache_config = kv_cache_config
        if self._mamba_state_copy_funcs is None:
            mamba_groups = get_mamba_groups(kv_cache_config)
            mamba_types = {spec.mamba_type for spec in mamba_groups}
            copy_funcs = self.model.get_mamba_state_copy_funcs(mamba_types)
            validate_mamba_state_copy_funcs(mamba_groups, copy_funcs)
            self._mamba_state_copy_funcs = copy_funcs
        # Both SD and DS conv layouts support a >0 spec-decode shift: the
        # fused pre-copy kernel (``_copy_mamba_state_block``) applies the
        # ``token_bias = num_accepted - 1`` window shift per conv layout
        # (SD: contiguous slice; DS: per-dim-row strided slice), matching
        # the V1 ``get_conv_copy_spec`` semantics.
        self._mamba_ctx = MambaSpecDecodeGPUContext.create(
            max_num_reqs=self.max_num_reqs,
            kv_cache_config=kv_cache_config,
            copy_funcs=self._mamba_state_copy_funcs,
            forward_context=self.vllm_config.compilation_config.static_forward_context,
            device=self.device,
        )
        mamba_group_ids = self._mamba_ctx.mamba_group_ids
        # Under PP a step's postprocess runs after later steps re-gathered the
        # batch-ordered input tables, so state copies read the per-request-slot
        # tables. Aligned state indices are for the current batch only.
        self._mamba_ctx.initialize_from_forward_context(
            kv_cache_config,
            self.vllm_config.compilation_config.static_forward_context,
            self._mamba_state_copy_funcs,
            [block_tables.block_tables[gid].gpu for gid in mamba_group_ids],
            [block_tables.input_block_tables[gid] for gid in mamba_group_ids],
        )

    def preprocess_state(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        """Prepare each request's Mamba slot before the forward.

        Copy from the worker's previous live column to its actual new column.
        Dummy runs skip this.
        """
        if not self.prefix_caching:
            return
        num_reqs = input_batch.num_reqs
        if num_reqs == 0:
            return
        ctx = self._mamba_ctx
        assert ctx is not None

        replayssm = ctx.replayssm
        # This decision kernel fast-exits per request when no block boundary is
        # crossed. Avoiding the launch would require a CPU sync under async
        # scheduling.
        block = 256
        grid = (triton.cdiv(num_reqs, block),)
        preprocess_mamba_align_fused_kernel[grid](
            input_batch.idx_mapping,
            self._mamba_state_idx_gpu,
            num_computed_tokens,
            input_batch.query_start_loc,
            self.num_accepted_tokens_gpu,
            self._mamba_src_col_gpu,
            self._mamba_src_off_gpu,
            num_reqs,
            BLOCK_SIZE=block,
            MAMBA_BLOCK_SIZE=ctx.block_size,
        )

        ctx.run_fused_precopy(
            num_reqs,
            self._mamba_state_idx_gpu,
            self._mamba_src_col_gpu,
            self._mamba_src_off_gpu,
            input_batch.idx_mapping,
        )
        if replayssm is not None:
            # After the pre-copy, which also reads the null block for a missing
            # source: resetting fresh slots last wins.
            replayssm.reset_new_slots(
                idx_mapping=input_batch.idx_mapping,
                src_cols=self._mamba_src_col_gpu,
                dst_cols=self._mamba_state_idx_gpu,
                num_reqs=num_reqs,
            )
        if self._rhdiag_on and not self._rhdiag_rank_checked:
            # torch.distributed is up by the first real step.
            self._rhdiag_rank_checked = True
            self._rhdiag_on = rhdiag_log_this_rank()
        if self._rhdiag_on:
            # Snapshot in prepare_attn, once the aligned (kernel) state ids for
            # this step exist.
            self._rhdiag_want_snapshot = True
            self._rhdiag_drain(block=False)

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        assert ubatch_idx == 0, "DBO is not supported"
        assert model_specific_attn_metadata is None
        if cudagraph_mode == CUDAGraphMode.FULL:
            num_reqs = input_batch.num_reqs_after_padding
            num_tokens = input_batch.num_tokens_after_padding
        else:
            num_reqs = input_batch.num_reqs
            num_tokens = input_batch.num_tokens
        query_start_loc_cpu = torch.from_numpy(input_batch.query_start_loc_np)
        # Prefer the promised bound: a capture dummy's measured max is its even
        # split, not the length the graph must replay.
        max_query_len = input_batch.max_query_len
        if max_query_len is None:
            max_query_len = input_batch.num_scheduled_tokens.max().item()
        seq_lens_cpu_upper_bound = input_batch.seq_lens_cpu_upper_bound
        if for_capture:
            # Capture with worst-case max_seq_len so the graph is valid at any replay.
            max_seq_len = self.max_model_len
        else:
            max_seq_len = seq_lens_cpu_upper_bound[:num_reqs].max().item()

        is_prefilling_np = input_batch.is_prefilling_np
        if input_batch.prefill_runs_as_decode_np is not None:
            # A prompt tail the scheduler padded with placeholder drafts must run
            # as a spec-decode row: the prefill kernels can't roll them back.
            is_prefilling_np = is_prefilling_np & ~input_batch.prefill_runs_as_decode_np
        is_prefilling = torch.zeros(num_reqs, dtype=torch.bool, device="cpu")
        is_prefilling[: input_batch.num_reqs] = torch.from_numpy(is_prefilling_np)
        # During CUDAGraph capture, num_decode_draft_tokens_cpu and num_accepted_tokens
        # are created by attn_metadata_builder.build_for_cudagraph_capture, so we only
        # compute them during actual (non-capture) forward execution.
        num_accepted_tokens = None
        num_decode_draft_tokens_cpu = None
        if not for_capture and self.vllm_config.num_speculative_tokens > 0:
            accepted_batch = self._mamba_num_accepted_tokens_batch
            if accepted_batch is None:
                num_accepted_tokens = self.num_accepted_tokens_gpu.new_ones(num_reqs)
            else:
                num_accepted_tokens = accepted_batch[:num_reqs]
                num_accepted_tokens[input_batch.num_reqs :].fill_(1)
            num_accepted_tokens[: input_batch.num_reqs] = self.num_accepted_tokens_gpu[
                input_batch.idx_mapping
            ]

            # GDN uses >= 0 to select spec-decode rows, so non-decode rows
            # need the -1 sentinel. Decode rows without drafts stay spec rows:
            # only that path applies the previous step's accepted offset.
            num_decode_draft_tokens_np = np.full(num_reqs, -1, dtype=np.int32)
            num_draft_tokens_per_req = input_batch.num_draft_tokens_per_req
            if num_draft_tokens_per_req is None:
                num_draft_tokens_per_req = np.zeros(input_batch.num_reqs, np.int32)
            # Test request state, not num_scheduled_tokens == draft_count+1:
            # adaptive rewrites num_scheduled_tokens to an even split, so that
            # equality rarely holds and would demote every verify row to decode.
            is_decode = (
                ~is_prefilling_np
                & (input_batch.num_scheduled_tokens > 0)
                & (
                    input_batch.num_scheduled_tokens
                    <= self.vllm_config.num_speculative_tokens + 1
                )
            )
            num_decode_draft_tokens_np[: input_batch.num_reqs] = np.where(
                is_decode, num_draft_tokens_per_req, -1
            )
            num_decode_draft_tokens_cpu = torch.from_numpy(num_decode_draft_tokens_np)

        if self.prefix_caching:
            ctx = self._mamba_ctx
            assert ctx is not None
            aligned_index_builders = []
            for group_idx, group_id in enumerate(ctx.mamba_group_ids):
                for group in attn_groups[group_id]:
                    builder = group.get_metadata_builder(0)
                    if hasattr(builder, "mamba_aligned_state_indices"):
                        aligned_index_builders.append((group_idx, builder))
            if aligned_index_builders:
                all_group_indices = ctx.compute_aligned_state_indices(
                    input_batch.seq_lens, num_reqs
                )
                assert ctx.aligned_state_indices is not None
                for group_idx, builder in aligned_index_builders:
                    aligned = all_group_indices[group_idx]
                    builder.mamba_aligned_state_indices = aligned
                    if isinstance(builder, Mamba2AttentionMetadataBuilder):
                        graph_size = builder.decode_cudagraph_max_bs
                        accepted = self._mamba_num_accepted_tokens_batch
                        builder.bind_mrv2_graph_inputs(
                            ctx.aligned_state_indices[group_idx, :graph_size],
                            None if accepted is None else accepted[:graph_size],
                        )
            if self._rhdiag_want_snapshot and not for_capture:
                self._rhdiag_want_snapshot = False
                self._rhdiag_snapshot(
                    input_batch,
                    block_tables,
                    all_group_indices if aligned_index_builders else None,
                )

        mamba_attn_metadata = MambaHybridAttnMetadata(
            is_prefilling=is_prefilling,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
        )
        attn_metadata = build_attn_metadata(
            attn_groups=attn_groups,
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            query_start_loc_gpu=input_batch.query_start_loc,
            query_start_loc_cpu=query_start_loc_cpu,
            max_query_len=max_query_len,
            seq_lens=input_batch.seq_lens,
            max_seq_len=max_seq_len,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            dcp_local_seq_lens=input_batch.dcp_local_seq_lens,
            positions=input_batch.positions,
            model_specific_attn_metadata=mamba_attn_metadata,
            for_cudagraph_capture=for_capture,
            rswa_prefix_lens=input_batch.prompt_lens,
        )
        if self._use_replayssm_trackers:
            self._replayssm_query_start_loc = None
            mamba_metadata = next(
                (
                    metadata
                    for metadata in attn_metadata.values()
                    if isinstance(metadata, Mamba2AttentionMetadata)
                ),
                None,
            )
            # Autotune dummy runs and draft capture can omit Mamba metadata.
            if mamba_metadata is not None:
                self._replayssm_query_start_loc = input_batch.query_start_loc
                replayssm_prefilling = (
                    torch.arange(num_reqs, device="cpu") >= mamba_metadata.num_decodes
                )
                async_tensor_h2d(
                    replayssm_prefilling, out=self._is_prefilling_gpu[:num_reqs]
                )
        if self.recoverssm is not None:
            self.recoverssm.record_step(
                attn_metadata, attn_groups, for_capture=for_capture
            )
        return attn_metadata

    # ------------------------------------------------------------------
    # RHDIAG: per-request Mamba/KDA state slot used by this step.
    # ------------------------------------------------------------------
    def _rhdiag_get_state_tensors(self) -> list[Any]:
        """[(group_id, layer_idx, tensor)] for layer 0 and a middle layer of
        every Mamba group (conv + recurrent views)."""
        if self._rhdiag_state_tensors is not None:
            return self._rhdiag_state_tensors
        out: list[Any] = []
        cfg = self._rhdiag_kv_cache_config
        ctx = self._mamba_ctx
        if cfg is not None and ctx is not None:
            for gid in ctx.mamba_group_ids:
                names = cfg.kv_cache_groups[gid].layer_names
                for li in sorted({0, len(names) // 2}):
                    if li < len(names):
                        for t in rhdiag_layer_tensors(self.vllm_config, names[li]):
                            if t.dtype.is_floating_point:
                                out.append((gid, li, t))
        self._rhdiag_state_tensors = out
        return out

    def _rhdiag_snapshot(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        aligned: torch.Tensor | None,
    ) -> None:
        ctx = self._mamba_ctx
        num_reqs = input_batch.num_reqs
        if ctx is None or num_reqs == 0:
            return
        idx = input_batch.idx_mapping[:num_reqs].long()
        rows = torch.arange(num_reqs, device=self.device)
        col = self._mamba_state_idx_gpu[idx].long()
        src = self._mamba_src_col_gpu[idx].long()
        parts = [col, src, self._mamba_src_off_gpu[idx].long()]
        for gid in ctx.mamba_group_ids:
            bt = block_tables[gid]
            parts.append(bt[rows, col.clamp(min=0)].long())
            parts.append(bt[rows, src.clamp(min=0)].long())
        if aligned is not None:
            # [G, num_reqs, slots] -> [num_reqs, G * slots]: the ids the KDA
            # kernels read/write this step (slot 0 = running state).
            parts.extend(
                aligned[:, :num_reqs].permute(1, 0, 2).reshape(num_reqs, -1).long().T
            )
        if RHDIAG_STATE_FINITE:
            # Finite flag of each request's slot-0 state, per sampled layer.
            state_ids = (
                aligned[0, :num_reqs, 0].long() if aligned is not None else parts[3]
            )
            for _, _, t in self._rhdiag_get_state_tensors():
                x = t.index_select(0, state_ids.clamp(min=0))
                parts.append(torch.isfinite(x.reshape(num_reqs, -1)).all(dim=1).long())
        snap = torch.stack(parts, dim=1)
        host = torch.empty(snap.shape, dtype=torch.int64, pin_memory=True)
        host.copy_(snap, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        self._rhdiag_pending.append(
            (
                RHDIAG_WSTEP[0],
                list(input_batch.req_ids[:num_reqs]),
                host,
                event,
                len(ctx.mamba_group_ids),
                None if aligned is None else int(aligned.shape[2]),
            )
        )

    def _rhdiag_drain(self, block: bool) -> None:
        with rhdiag_sync_ok():
            self._rhdiag_drain_impl(block)

    def _rhdiag_drain_impl(self, block: bool) -> None:
        import os as _os

        log_every = _os.environ.get("RH_DIAG_STATE_EVERY", "0") not in ("", "0")
        keep: list[Any] = []
        for item in self._rhdiag_pending:
            wstep, req_ids, host, event, n_groups, n_slots = item
            if not block and not event.query():
                keep.append(item)
                continue
            event.synchronize()
            arr = host.tolist()
            n_state = 3 + 2 * n_groups
            n_aligned = n_groups * n_slots if n_slots else 0
            tensors = self._rhdiag_get_state_tensors() if RHDIAG_STATE_FINITE else []
            for req_id, row in zip(req_ids, arr):
                col, src, off = row[0], row[1], row[2]
                phys = row[3:n_state]
                aligned_ids = row[n_state : n_state + n_aligned]
                finite = row[n_state + n_aligned :]
                key = (col, tuple(phys), tuple(aligned_ids[:1]))
                changed = self._rhdiag_last.get(req_id, (None,))[0] != key
                if RHDIAG_LIFECYCLE and (changed or log_every or src != col):
                    rhdiag_emit(
                        "state_slot",
                        wstep=wstep,
                        rank=rhdiag_rank(),
                        req=req_id,
                        col=col,
                        src_col=src,
                        prev_accepted=off + 1,
                        # per mamba group: [block at col, block at src_col]
                        blk=phys,
                        aligned=aligned_ids,
                    )
                self._rhdiag_last[req_id] = (key, wstep, col, phys, aligned_ids)
                if finite and not all(finite) and req_id not in self._rhdiag_state_bad:
                    self._rhdiag_state_bad.add(req_id)
                    rhdiag_emit(
                        "first_state_nonfinite",
                        wstep=wstep,
                        rank=rhdiag_rank(),
                        req=req_id,
                        col=col,
                        blk=phys,
                        aligned=aligned_ids,
                        layers=[
                            [gid, li, bool(f)]
                            for (gid, li, _), f in zip(tensors, finite)
                        ],
                    )
        self._rhdiag_pending = keep

    def rhdiag_forget(self, req_id: str) -> None:
        self._rhdiag_last.pop(req_id, None)
        self._rhdiag_state_bad.discard(req_id)

    def postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor | int,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> None:
        # Chunked prefill does not sample a token, so num_sampled can be 0.
        # Mamba treats num_accepted_tokens=1 as the neutral non-spec value.
        num_reqs = idx_mapping.shape[0]
        if num_reqs:
            if not isinstance(num_sampled, int):
                # idx_mapping may contain -1 sentinels (filtered rows) under PP; the
                # kernel skips them rather than scattering with a host-side gather.
                _scatter_num_accepted_kernel[(num_reqs,)](
                    idx_mapping,
                    num_sampled,
                    self.num_accepted_tokens_gpu,
                )
            else:
                # Fill with single value.
                _fill_num_accepted_kernel[(num_reqs,)](
                    idx_mapping,
                    self.num_accepted_tokens_gpu,
                    max(num_sampled, 1),
                )

        if self.recoverssm is not None:
            self.recoverssm.commit_step(
                num_sampled,
                idx_mapping,
                state_indices=(
                    self._mamba_state_idx_gpu if self.prefix_caching else None
                ),
                num_accepted_tokens=self.num_accepted_tokens_gpu,
            )

        if not num_reqs:
            return

        # Save the running state at a crossed block boundary when spec-decode
        # acceptance leaves the sequence non-block-aligned. num_computed_tokens
        # already holds the post-step advanced count.
        if (
            self.prefix_caching
            and num_computed_tokens is not None
            and self._mamba_ctx is not None
        ):
            self._mamba_ctx.run_fused_postprocess_align(
                num_reqs,
                self.num_accepted_tokens_gpu,
                self._mamba_state_idx_gpu,
                num_computed_tokens,
                idx_mapping,
            )

        self._publish_replayssm_trackers(
            idx_mapping,
            num_computed_tokens,
        )

    def _publish_replayssm_trackers(
        self,
        idx_mapping: torch.Tensor,
        num_computed_tokens: torch.Tensor | None,
    ) -> None:
        """Commit the accepted target transition to ReplaySSM trackers."""
        num_reqs = idx_mapping.shape[0]
        if not self._use_replayssm_trackers:
            return

        assert num_computed_tokens is not None
        query_start_loc, self._replayssm_query_start_loc = (
            self._replayssm_query_start_loc,
            None,
        )
        assert query_start_loc is not None, (
            "ReplaySSM postprocess requires the query_start_loc from "
            "the forward that produced this acceptance"
        )
        ctx = self._mamba_ctx
        assert ctx is not None and ctx.is_initialized
        replayssm = ctx.replayssm
        assert replayssm is not None
        replayssm.postprocess(
            idx_mapping=idx_mapping,
            query_metadata=query_start_loc,
            query_metadata_is_cumulative=True,
            num_computed_tokens=num_computed_tokens,
            num_computed_is_post_step=True,
            # Prefix migration can reset the live buffer to one for the
            # next step; use its snapshot in that case. Mode none never
            # runs the migration kernel, so the acceptance buffer is exact.
            num_accepted_tokens=(
                ctx.num_accepted_tokens_snapshot
                if self.prefix_caching
                else self.num_accepted_tokens_gpu
            ),
            is_prefilling=self._is_prefilling_gpu[:num_reqs],
            live_cols=(self._mamba_state_idx_gpu if self.prefix_caching else None),
            num_reqs=num_reqs,
        )


@triton.jit
def _scatter_num_accepted_kernel(
    idx_mapping_ptr,  # [num_reqs] batch_idx -> req_state_idx (-1 to skip)
    num_sampled_ptr,  # [num_reqs]
    num_accepted_ptr,  # [max_num_reqs]
):
    row = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + row)
    if req_state_idx < 0:
        return
    num_sampled = tl.load(num_sampled_ptr + row)
    tl.store(num_accepted_ptr + req_state_idx, tl.maximum(num_sampled, 1))


@triton.jit
def _fill_num_accepted_kernel(
    idx_mapping_ptr,  # [num_reqs] batch_idx -> req_state_idx (-1 to skip)
    num_accepted_ptr,  # [max_num_reqs]
    num_sampled,
):
    row = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + row)
    if req_state_idx < 0:
        return
    tl.store(num_accepted_ptr + req_state_idx, num_sampled)
