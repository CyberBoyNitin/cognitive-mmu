"""Feedback learning loop and policy versioning/rollback."""
from __future__ import annotations

import json
from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore
from .cache_policy import CachePolicyEngine
from .decisions import DecisionInspector
from .predictive_optimizer import PredictiveOptimizer
from .retrieval_optimizer import RetrievalOptimizer
from .scheduler import ResourceAwareScheduler
from .telemetry import TelemetryEngine


class PolicyRegistry:
    def __init__(self, store: LifecycleStore) -> None:
        self.store = store

    def register(self, policy_type: str, config: dict[str, Any]) -> str:
        version = (
            f"{policy_type}-v{self.store.next_sequence('policy_version'):03d}"
        )
        self.store.insert(
            "policy_versions", version=version, policy_type=policy_type,
            config_json=config, created_at=utc_now(), active=0, rollback_of="",
        )
        return version

    def activate(self, version: str) -> bool:
        row = self.store.get("policy_versions", "version", version)
        if row is None:
            return False
        for other in self.store.rows("policy_versions", {"policy_type": row["policy_type"]}, limit=1000):
            self.store.update("policy_versions", "version", other["version"], active=0)
        return self.store.update("policy_versions", "version", version, active=1)

    def current(self, policy_type: str) -> dict[str, Any] | None:
        rows = self.store.rows(
            "policy_versions", {"policy_type": policy_type, "active": 1}, limit=1
        )
        return rows[0] if rows else None

    def rollback(self, version: str) -> bool:
        row = self.store.get("policy_versions", "version", version)
        if row is None:
            return False
        restored = self.register(row["policy_type"], row.get("config", {}))
        self.store.update(
            "policy_versions", "version", restored, rollback_of=version
        )
        return self.activate(restored)


class FeedbackLoop:
    """OBSERVE -> EVALUATE -> SELECT -> EXECUTE -> MEASURE -> UPDATE."""

    def __init__(
        self,
        store: LifecycleStore,
        telemetry: TelemetryEngine,
        retrieval: RetrievalOptimizer,
        predictive: PredictiveOptimizer,
        cache: CachePolicyEngine,
        scheduler: ResourceAwareScheduler,
        decisions: DecisionInspector,
        settings: Settings | None = None,
    ) -> None:
        self.store = store
        self.telemetry = telemetry
        self.retrieval = retrieval
        self.predictive = predictive
        self.cache = cache
        self.scheduler = scheduler
        self.decisions = decisions
        self.settings = settings or Settings()
        self.policies = PolicyRegistry(store)
        self.cycles = 0
        root = self.policies.register("adaptive", {"policy": self.settings.adaptive_policy})
        self.policies.activate(root)

    def observe(
        self, task_id: str, success: bool, latency_ms: float, bytes_used: int = 0
    ) -> dict[str, Any]:
        return self.telemetry.emit(
            "TASK_COMPLETED" if success else "TASK_FAILED",
            task_id=task_id, latency_ms=latency_ms,
            resource_bytes=bytes_used, outcome="success" if success else "failure",
        )

    def evaluate(self, task_id: str) -> dict[str, Any]:
        events = self.telemetry.query(task_id=task_id)
        hits = sum(1 for e in events if e["operation"] == "CACHE_HIT")
        misses = sum(1 for e in events if e["operation"] == "CACHE_MISS")
        useful = sum(1 for e in events if e["operation"] == "PREFETCH_USEFUL")
        wasted = sum(1 for e in events if e["operation"] == "PREFETCH_WASTED")
        return {
            "events": len(events), "cache_hits": hits, "cache_misses": misses,
            "cache_hit_rate": hits / (hits + misses) if hits + misses else 0.0,
            "prefetch_useful": useful, "prefetch_wasted": wasted,
            "prefetch_precision": useful / (useful + wasted) if useful + wasted else 0.0,
        }

    def cycle(
        self,
        task_id: str,
        success: bool,
        latency_ms: float,
        retrieval_strategy: str = "hybrid",
        prediction_policy: str = "rule",
        retrieval_success: bool = True,
        retrieval_latency_ms: float = 0.0,
        prefetch_useful: bool = False,
        bytes_used: int = 0,
    ) -> dict[str, Any]:
        self.observe(task_id, success, latency_ms, bytes_used)
        evaluation = self.evaluate(task_id)
        self.retrieval.record(
            retrieval_strategy, retrieval_success, retrieval_latency_ms,
            relevance=1.0 if retrieval_success else 0.0,
        )
        self.predictive.record(
            prediction_policy, prefetch_useful, latency_ms,
            caused_pressure=bytes_used > self.settings.cpu_memory_budget_bytes,
        )
        selected_retrieval = self.retrieval.select("adaptive task")
        selected_prediction = self.predictive.select_policy({"task_aware": True})
        decision_id = self.decisions.record(
            action=f"ADAPT_POLICY:{selected_retrieval}/{selected_prediction}",
            reason=json.dumps(evaluation, sort_keys=True),
            alternatives=["hybrid", "rule", "lru", "v06"],
            estimated_cost=latency_ms, expected_benefit=evaluation["cache_hit_rate"],
            confidence=evaluation["prefetch_precision"],
            policy_version=self.policies.current("adaptive")["version"]
            if self.policies.current("adaptive") else "v0.7-baseline",
        )
        self.decisions.update_outcome(
            decision_id, latency_ms, "success" if success else "failure", success
        )
        version = self.policies.register(
            "adaptive", {"retrieval": selected_retrieval, "prediction": selected_prediction}
        )
        self.policies.activate(version)
        self.cycles += 1
        return {
            "cycle": self.cycles, "evaluation": evaluation,
            "selected_retrieval": selected_retrieval,
            "selected_prediction": selected_prediction,
            "decision_id": decision_id, "policy_version": version,
        }

    def statistics(self) -> dict[str, Any]:
        return {
            "cycles": self.cycles,
            "telemetry": self.telemetry.stats(),
            "retrieval": self.retrieval.statistics(),
            "prediction": self.predictive.statistics(),
            "cache": self.cache.statistics(),
            "scheduler": self.scheduler.statistics(),
            "current_policy": self.policies.current("adaptive"),
        }

    def rollback(self, version: str) -> bool:
        return self.policies.rollback(version)
