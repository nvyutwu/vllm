# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vllm:kv_offload_cpu_chunk_stores counts completed stores per KV cache group."""

from vllm.v1.kv_offload.base import (
    OffloadKey,
    ReqContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.common import CPUOffloadingMetrics
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec

_CTX = ReqContext(req_id="", kv_transfer_params=None)
_TRIGGER = StoreTrigger.ON_COMPUTE


def key(i: int, group: int) -> OffloadKey:
    return make_offload_key(str(i).encode(), group)


def reduced_stats(manager: CPUOffloadingManager) -> dict[str, int | float]:
    stats = manager.get_stats()
    assert stats is not None
    return stats.reduce()


def stores(reduced: dict[str, int | float], group: str) -> int | float | None:
    return reduced.get(f"{CPUOffloadingMetrics.CPU_CHUNK_STORES}:{(group,)}")


def test_chunk_stores_counted_per_group_on_completion_only():
    manager = CPUOffloadingManager(num_chunks=4)
    keys = [key(1, 3), key(2, 3), key(3, 0)]
    out = manager.prepare_store(keys, _CTX, trigger=_TRIGGER)
    assert out is not None
    # Nothing is counted until the store completes.
    assert stores(reduced_stats(manager), "3") is None

    manager.complete_store(out.keys_to_store, _CTX, trigger=_TRIGGER)
    reduced = reduced_stats(manager)
    assert stores(reduced, "3") == 2
    assert stores(reduced, "0") == 1
    # Counters are deltas, drained by get_stats().
    assert stores(reduced_stats(manager), "3") is None


def test_failed_store_is_not_counted():
    manager = CPUOffloadingManager(num_chunks=2)
    out = manager.prepare_store([key(1, 0)], _CTX, trigger=_TRIGGER)
    assert out is not None
    manager.complete_store(out.keys_to_store, _CTX, trigger=_TRIGGER, success=False)
    assert stores(reduced_stats(manager), "0") is None


def test_chunk_stores_metric_is_defined_with_group_label():
    defs = CPUOffloadingSpec.build_metric_definitions({})
    assert defs[CPUOffloadingMetrics.CPU_CHUNK_STORES].labelnames == ("group",)
