# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV cache metrics tracking."""

import random
import time
from collections import deque
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm.v1.core.kv_cache_utils import get_group_id
from vllm.v1.metrics.stats import KVCacheEvictionEvent

# Label for cached blocks whose group id is unknown to the collector.
UNKNOWN_GROUP_KIND = "unknown"


def kv_cache_group_kinds(kv_cache_config: "KVCacheConfig") -> tuple[str, ...]:
    """Short kind label per KV cache group id: `attention` or `mamba`.

    Used to split eviction metrics by cache type on hybrid models, where
    attention (MLA) blocks and recurrent (KDA/Mamba) state blocks share one
    block pool but have very different value per block. A group is labeled by
    its first layer's spec; other spec types use their lowercased class name.
    """
    from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec

    kinds: list[str] = []
    for group in kv_cache_config.kv_cache_groups:
        spec = next(iter(group.kv_cache_specs.values()), None)
        if isinstance(spec, MambaSpec):
            kinds.append("mamba")
        elif isinstance(spec, AttentionSpec):
            kinds.append("attention")
        elif spec is None:
            kinds.append(UNKNOWN_GROUP_KIND)
        else:
            kinds.append(type(spec).__name__.removesuffix("Spec").lower() or "other")
    return tuple(kinds)


class BlockMetricsState:
    """Tracks lifecycle metrics for a single KV cache block."""

    def __init__(self):
        now_ns = time.monotonic_ns()
        self.birth_time_ns = now_ns
        self.last_access_ns = now_ns
        # Bounded to prevent unbounded growth if a block is accessed many times.
        self.access_history: deque[int] = deque(maxlen=4)
        # Last time the block's ref_cnt dropped to 0, i.e. it entered the free
        # (evictable) queue. None while it has never been released.
        self.release_ns: int | None = None

    def record_release(self) -> None:
        self.release_ns = time.monotonic_ns()

    def get_free_seconds(self) -> float | None:
        """Seconds since the block last became evictable, or None."""
        if self.release_ns is None:
            return None
        return (time.monotonic_ns() - self.release_ns) / 1e9

    def record_access(self) -> None:
        now_ns = time.monotonic_ns()
        self.last_access_ns = now_ns
        self.access_history.append(now_ns)

    def get_lifetime_seconds(self) -> float:
        now_ns = time.monotonic_ns()
        return (now_ns - self.birth_time_ns) / 1e9

    def get_idle_time_seconds(self) -> float:
        now_ns = time.monotonic_ns()
        return (now_ns - self.last_access_ns) / 1e9

    def get_reuse_gaps_seconds(self) -> list[float]:
        if len(self.access_history) < 2:
            return []
        history = list(self.access_history)
        return [(history[i] - history[i - 1]) / 1e9 for i in range(1, len(history))]


class KVCacheMetricsCollector:
    """Collects KV cache residency metrics with sampling."""

    def __init__(self, sample_rate: float = 0.01):
        assert 0 < sample_rate <= 1.0, (
            f"sample_rate must be in (0, 1.0], got {sample_rate}"
        )
        self.sample_rate = sample_rate

        self.block_metrics: dict[int, BlockMetricsState] = {}

        self._eviction_events: list[KVCacheEvictionEvent] = []
        # Group id -> kind label, set by the owner once the KV cache config is
        # known. Empty means every cached eviction is labeled "unknown".
        self.group_kinds: tuple[str, ...] = ()
        # Unsampled count of cached-block evictions (prefix-cache entries lost)
        # per group kind since the last drain. One dict update per eviction.
        self._cached_evictions: dict[str, int] = {}

    def set_group_kinds(self, group_kinds: Sequence[str]) -> None:
        self.group_kinds = tuple(group_kinds)

    def _group_kind(self, block: "KVCacheBlock") -> str | None:
        """Kind of the cached block's group, or None for an uncached block."""
        block_hash = block.block_hash
        if block_hash is None:
            return None
        group_id = get_group_id(block_hash)
        if 0 <= group_id < len(self.group_kinds):
            return self.group_kinds[group_id]
        return UNKNOWN_GROUP_KIND

    def should_sample_block(self) -> bool:
        return random.random() < self.sample_rate

    def on_block_allocated(self, block: "KVCacheBlock") -> None:
        if self.should_sample_block():
            self.block_metrics[block.block_id] = BlockMetricsState()

    def on_block_accessed(self, block: "KVCacheBlock") -> None:
        metrics = self.block_metrics.get(block.block_id)
        if metrics:
            metrics.record_access()

    def on_block_released(self, block: "KVCacheBlock") -> None:
        """The block's ref_cnt dropped to 0: it is now an eviction candidate."""
        metrics = self.block_metrics.get(block.block_id)
        if metrics:
            metrics.record_release()

    def on_block_evicted(self, block: "KVCacheBlock") -> None:
        """Called before the block's cached hash (if any) is removed.

        BlockPool calls this for every block taken from the free queue, cached
        or not. Only a cached block loses a prefix-cache entry; those are
        counted (unsampled) per group kind, and sampled ones also report the
        time they sat evictable (`free_seconds`).
        """
        group_kind = self._group_kind(block)
        if group_kind is not None:
            self._cached_evictions[group_kind] = (
                self._cached_evictions.get(group_kind, 0) + 1
            )
        metrics = self.block_metrics.pop(block.block_id, None)
        if not metrics:
            return

        lifetime = metrics.get_lifetime_seconds()
        idle_time = metrics.get_idle_time_seconds()
        reuse_gaps = tuple(metrics.get_reuse_gaps_seconds())

        self._eviction_events.append(
            KVCacheEvictionEvent(
                lifetime_seconds=lifetime,
                idle_seconds=idle_time,
                reuse_gaps_seconds=reuse_gaps,
                group_kind=group_kind,
                free_seconds=(
                    metrics.get_free_seconds() if group_kind is not None else None
                ),
            )
        )

    def reset(self) -> None:
        """Clear all state on cache reset."""
        self.block_metrics.clear()
        self._eviction_events.clear()
        self._cached_evictions.clear()

    def drain_events(self) -> list[KVCacheEvictionEvent]:
        events = self._eviction_events
        self._eviction_events = []
        return events

    def drain_cached_evictions(self) -> dict[str, int]:
        """Cached-block evictions per group kind since the last drain."""
        counts = self._cached_evictions
        self._cached_evictions = {}
        return counts
