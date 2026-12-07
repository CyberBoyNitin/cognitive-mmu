"""Configurable execution-cache placement and eviction policy."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable

from ...core.config import Settings
from ..cache_handle import KVCacheHandle
from ..cache_types import StorageTier


def _age(timestamp: str) -> float:
    try:
        dt = datetime.fromisoformat(timestamp)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, time.time() - dt.timestamp())
    except (ValueError, TypeError):
        return 0.0


@dataclass
class ResidencyDecision:
    cache_address: str
    tier: str
    value: float
    components: dict[str, float]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "cache_address": self.cache_address,
            "tier": self.tier,
            "value": round(self.value, 6),
            "components": {k: round(v, 6) for k, v in self.components.items()},
            "reason": self.reason,
        }


class CacheResidencyPolicy:
    """Scores caches for placement only; never overrides compatibility checks."""

    DEFAULT_WEIGHTS = {
        "expected_reuse": 1.5, "task_relevance": 1.2, "historical_reuse": 1.0,
        "reload_cost": 0.8, "size_efficiency": 0.5, "staleness": 0.7,
        "storage_pressure": 0.6,
    }

    def __init__(self, settings: Settings | None = None, weights: dict[str, float] | None = None) -> None:
        self.settings = settings or Settings()
        self.weights = dict(self.DEFAULT_WEIGHTS)
        if weights:
            self.weights.update(weights)

    def calculate_cache_value(
        self, handle: KVCacheHandle, context: dict[str, Any] | None = None
    ) -> tuple[float, dict[str, float]]:
        context = context or {}
        expected_reuse = float(context.get("expected_reuse", 0.0))
        task_relevance = float(context.get("task_relevance", 0.0))
        historical = min(1.0, handle.reuse_count / 5.0)
        reload_cost = min(1.0, handle.byte_size / max(1, self.settings.kv_cpu_cache_bytes))
        max_bytes = max(1, self.settings.kv_cpu_cache_bytes)
        size_efficiency = 1.0 - min(1.0, handle.byte_size / max_bytes)
        staleness = 1.0 - math.exp(
            -_age(handle.last_accessed or handle.created_at) / max(1.0, self.settings.recency_tau_seconds)
        )
        pressure = float(context.get("storage_pressure", 0.0))
        components = {
            "expected_reuse": min(1.0, expected_reuse),
            "task_relevance": min(1.0, task_relevance),
            "historical_reuse": historical,
            "reload_cost": reload_cost,
            "size_efficiency": size_efficiency,
            "staleness": staleness,
            "storage_pressure": min(1.0, pressure),
        }
        positive = sum(
            self.weights[k] * components[k] for k in
            ("expected_reuse", "task_relevance", "historical_reuse", "reload_cost", "size_efficiency")
        )
        negative = sum(
            self.weights[k] * components[k] for k in ("staleness", "storage_pressure")
        )
        value = max(0.0, min(1.0, positive - negative))
        return value, components

    def select_cache_tier(
        self, handle: KVCacheHandle, context: dict[str, Any] | None = None
    ) -> ResidencyDecision:
        value, components = self.calculate_cache_value(handle, context)
        if value >= 0.75:
            tier, reason = StorageTier.GPU.value, "high_cache_value"
        elif value >= 0.35 or not self.settings.kv_nvme_offload_enabled:
            tier, reason = StorageTier.CPU.value, "moderate_cache_value"
        else:
            tier, reason = StorageTier.NVME.value, "cold_cache_value"
        return ResidencyDecision(str(handle.cache_address), tier, value, components, reason)

    def admit_execution_cache(
        self, handle: KVCacheHandle, context: dict[str, Any] | None = None
    ) -> ResidencyDecision:
        decision = self.select_cache_tier(handle, context)
        if decision.value < 0.20:
            decision.reason = "admission_rejected_low_value"
            decision.tier = "REJECTED"
        return decision

    def promote_execution_cache(
        self, handle: KVCacheHandle, context: dict[str, Any] | None = None
    ) -> ResidencyDecision:
        decision = self.select_cache_tier(handle, context)
        decision.tier = StorageTier.GPU.value
        decision.reason = "promotion_requested"
        return decision

    def demote_execution_cache(
        self, handle: KVCacheHandle, target: StorageTier,
        context: dict[str, Any] | None = None,
    ) -> ResidencyDecision:
        decision = self.select_cache_tier(handle, context)
        decision.tier = target.value
        decision.reason = "demotion_requested"
        return decision

    def select_cache_eviction_candidate(
        self,
        handles: Iterable[KVCacheHandle],
        context: dict[str, Any] | None = None,
        protected: set[str] | None = None,
    ) -> ResidencyDecision | None:
        protected = protected or set()
        scored = []
        for handle in handles:
            addr = str(handle.cache_address)
            if addr in protected:
                continue
            value, components = self.calculate_cache_value(handle, context)
            scored.append(
                ResidencyDecision(addr, handle.tier.value, value, components, "lowest_cache_value")
            )
        if not scored:
            return None
        scored.sort(key=lambda d: (d.value, d.cache_address))
        return scored[0]

    def statistics(self) -> dict[str, Any]:
        return {"weights": dict(self.weights), "version": "v0.3"}
