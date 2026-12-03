# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cache-lifetime instrumentation: GPU free-age at eviction per group kind,
unsampled cached-eviction counts, and the prompt recompute split."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_metrics import (
    UNKNOWN_GROUP_KIND,
    KVCacheMetricsCollector,
    kv_cache_group_kinds,
)
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    make_block_hash_with_group_id,
)
from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec
from vllm.v1.metrics.stats import PrefillStats, PromptTokenStats

SEC = 1_000_000_000


def _cached_block(block_id: int, group_id: int) -> KVCacheBlock:
    block = KVCacheBlock(block_id)
    block.set_block_hash(
        make_block_hash_with_group_id(BlockHash(f"h{block_id}".encode()), group_id)
    )
    return block


def test_group_kinds_from_kv_cache_config():
    mamba = object.__new__(MambaSpec)
    attn = object.__new__(MLAAttentionSpec)
    config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(kv_cache_specs={"l0": mamba, "l1": mamba}),
            SimpleNamespace(kv_cache_specs={"l2": mamba}),
            SimpleNamespace(kv_cache_specs={"l3": attn}),
            SimpleNamespace(kv_cache_specs={}),
        ]
    )
    assert kv_cache_group_kinds(config) == (  # type: ignore[arg-type]
        "mamba",
        "mamba",
        "attention",
        UNKNOWN_GROUP_KIND,
    )


def test_cached_evictions_counted_unsampled_per_kind():
    collector = KVCacheMetricsCollector(sample_rate=0.01)
    collector.set_group_kinds(["mamba", "attention"])
    with patch("random.random", return_value=1.0):  # never sample
        for block in (_cached_block(1, 0), _cached_block(2, 1), _cached_block(3, 1)):
            collector.on_block_allocated(block)
            collector.on_block_evicted(block)
    # An uncached block is not a prefix-cache eviction.
    collector.on_block_evicted(KVCacheBlock(4))
    # A group id outside the known kinds is labeled unknown.
    collector.on_block_evicted(_cached_block(5, 7))

    assert collector.drain_events() == []
    assert collector.drain_cached_evictions() == {
        "mamba": 1,
        "attention": 2,
        UNKNOWN_GROUP_KIND: 1,
    }
    assert collector.drain_cached_evictions() == {}


def test_sampled_event_reports_free_age_since_release():
    collector = KVCacheMetricsCollector(sample_rate=1.0)
    collector.set_group_kinds(["attention"])
    block = _cached_block(1, 0)
    with patch("time.monotonic_ns", return_value=10 * SEC):
        collector.on_block_allocated(block)
    with patch("time.monotonic_ns", return_value=40 * SEC):
        collector.on_block_released(block)
    with patch("time.monotonic_ns", return_value=130 * SEC):
        collector.on_block_evicted(block)

    (event,) = collector.drain_events()
    assert event.group_kind == "attention"
    assert event.free_seconds == pytest.approx(90.0)
    assert event.lifetime_seconds == pytest.approx(120.0)


def test_sampled_uncached_event_has_no_free_age():
    collector = KVCacheMetricsCollector(sample_rate=1.0)
    block = KVCacheBlock(1)
    collector.on_block_allocated(block)
    collector.on_block_released(block)
    collector.on_block_evicted(block)
    (event,) = collector.drain_events()
    assert event.group_kind is None
    assert event.free_seconds is None


def test_block_pool_reports_release_and_eviction_by_group():
    collector = KVCacheMetricsCollector(sample_rate=1.0)
    collector.set_group_kinds(["mamba", "attention"])
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        metrics_collector=collector,
    )
    with patch("time.monotonic_ns", return_value=1 * SEC):
        blocks = pool.get_new_blocks(2)
    for block, group_id in zip(blocks, (0, 1)):
        block_hash = make_block_hash_with_group_id(
            BlockHash(f"p{block.block_id}".encode()), group_id
        )
        block.set_block_hash(block_hash)
        pool.cached_block_hash_to_block.insert(block_hash, block)
    with patch("time.monotonic_ns", return_value=5 * SEC):
        pool.free_blocks(blocks)
    # Two fresh allocations take the two cached blocks off the LRU queue.
    with patch("time.monotonic_ns", return_value=65 * SEC):
        pool.get_new_blocks(2)

    assert collector.drain_cached_evictions() == {"mamba": 1, "attention": 1}
    events = [e for e in collector.drain_events() if e.group_kind is not None]
    assert sorted(str(e.group_kind) for e in events) == ["attention", "mamba"]
    assert all(e.free_seconds == pytest.approx(60.0) for e in events)


def test_prefill_stats_split_state_rollback_from_true_miss():
    stats = PrefillStats()
    # 100-token prompt; attention KV cached for 72 tokens, but the last
    # resumable recurrent state is at 40.
    stats.set(
        num_prompt_tokens=100,
        num_local_cached_tokens=40,
        num_external_cached_tokens=0,
        local_attention_hit_tokens=72,
    )
    assert stats.num_computed_tokens == 60
    assert stats.num_state_rollback_tokens == 32
    assert stats.num_true_miss_tokens == 28

    # A CPU-tier load that reaches past the attention hit leaves no rollback.
    stats.set(
        num_prompt_tokens=100,
        num_local_cached_tokens=40,
        num_external_cached_tokens=40,
        local_attention_hit_tokens=72,
    )
    assert stats.num_state_rollback_tokens == 0

    # Unknown attention hit (default 0) keeps the old behaviour.
    stats.set(
        num_prompt_tokens=100, num_local_cached_tokens=10, num_external_cached_tokens=0
    )
    assert stats.num_state_rollback_tokens == 0
    assert stats.num_true_miss_tokens == 90


def test_prompt_token_stats_recompute_causes_partition_computed():
    pts = PromptTokenStats()
    a = PrefillStats()
    a.set(100, 40, 0, local_attention_hit_tokens=72)
    b = PrefillStats()
    b.set(50, 0, 10, local_attention_hit_tokens=0)
    pts.update_from_output(a)
    pts.update_from_output(b)
    by_cause = {c: pts.get_by_recompute_cause(c) for c in pts.RECOMPUTE_CAUSES}
    assert by_cause == {"true_miss": 68, "state_rollback": 32}
    assert sum(by_cause.values()) == pts.computed
    with pytest.raises(ValueError):
        pts.get_by_recompute_cause("bogus")
