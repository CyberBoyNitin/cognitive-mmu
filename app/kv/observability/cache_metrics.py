"""Aggregated execution-memory metrics from actual backend state."""
from __future__ import annotations

from typing import Any

from ..cache_transfer import CacheTransferEngine
from ..cache_types import StorageTier
from .cache_events import CacheEventEmitter


class CacheMetrics:
    def __init__(
        self,
        emitter: CacheEventEmitter,
        transfer: CacheTransferEngine,
        storages: dict[StorageTier, Any],
        adapter: Any,
        lifecycle: Any,
    ) -> None:
        self.emitter = emitter
        self.transfer = transfer
        self.storages = storages
        self.adapter = adapter
        self.lifecycle = lifecycle

    def snapshot(self) -> dict[str, Any]:
        tiers = {
            tier.value: {
                "capacity_bytes": getattr(backend, "capacity_bytes", None),
                "used_bytes": backend.size_bytes(),
                "objects": backend.count(),
                "health": backend.health(),
            }
            for tier, backend in self.storages.items()
        }
        events = self.emitter.counts
        hits = events.get("KV_CACHE_HIT", 0)
        misses = events.get("KV_CACHE_MISS", 0)
        adapter_stats = self.adapter.get_cache_stats()
        return {
            "tiers": tiers,
            "cache": {
                "hits": hits,
                "misses": misses,
                "hit_rate": hits / (hits + misses) if hits + misses else 0.0,
                "adapter": adapter_stats,
                "lifecycle": self.lifecycle.status(),
            },
            "transfers": self.transfer.statistics(),
            "events": dict(sorted(events.items())),
        }
