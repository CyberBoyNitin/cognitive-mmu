"""Comparable cache eviction policies with adaptive hybrid selection."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore

POLICIES = ("lru", "lfu", "cost_aware", "task_aware", "hybrid")


@dataclass
class CacheCandidate:
    cache_id: str
    last_access: float
    access_count: int
    byte_size: int
    restore_cost_ms: float = 0.0
    task_relevance: float = 0.0
    pinned: bool = False
    in_flight: bool = False


class CachePolicyEngine:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.active = (
            self.settings.adaptive_policy if self.settings.adaptive_policy in POLICIES else "hybrid"
        )
        self.stats: dict[str, dict[str, float]] = {
            name: {"evictions": 0.0, "hits": 0.0, "cost_ms": 0.0}
            for name in POLICIES
        }

    def set_policy(self, policy: str) -> None:
        if policy not in POLICIES:
            raise ValueError(f"Unknown cache policy: {policy}")
        self.active = policy

    def select_victim(
        self, candidates: list[CacheCandidate], policy: str | None = None
    ) -> CacheCandidate | None:
        policy = policy or self.active
        eligible = [c for c in candidates if not c.pinned and not c.in_flight]
        if not eligible:
            return None
        now = time.time()

        def score(candidate: CacheCandidate) -> float:
            age = now - candidate.last_access
            if policy == "lru":
                return -age
            if policy == "lfu":
                return float(candidate.access_count)
            if policy == "cost_aware":
                return candidate.restore_cost_ms + candidate.byte_size / 1e6
            if policy == "task_aware":
                return candidate.task_relevance * 100 - age / 100
            return (
                0.4 * (-age / 100) + 0.2 * candidate.access_count
                + 0.2 * candidate.restore_cost_ms / 10
                + 0.2 * candidate.task_relevance * 10
            )

        chosen = min(eligible, key=lambda c: (score(c), c.cache_id))
        self.stats[policy]["evictions"] += 1
        return chosen

    def record_hit(self, policy: str | None = None, cost_ms: float = 0.0) -> None:
        name = policy or self.active
        self.stats[name]["hits"] += 1
        self.stats[name]["cost_ms"] += cost_ms

    def evaluate(
        self, workload: list[list[CacheCandidate]], policy: str
    ) -> dict[str, Any]:
        """Replay identical workloads; count victims and protected violations."""
        evictions = 0
        protected = 0
        for candidates in workload:
            victim = self.select_victim(list(candidates), policy)
            if victim is not None:
                evictions += 1
                if victim.pinned or victim.in_flight:
                    protected += 1
        return {
            "policy": policy, "workloads": len(workload),
            "evictions": evictions, "protected_violations": protected,
        }

    def statistics(self) -> dict[str, Any]:
        return {"active": self.active, "policies": {
            name: dict(values) for name, values in self.stats.items()
        }}
