"""Predictive paging optimization from measured prediction outcomes."""
from __future__ import annotations

from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore

POLICIES = ("no_prefetch", "rule", "historical", "task_aware", "learned")


class PredictiveOptimizer:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.base_threshold = self.settings.prediction_threshold
        self._stats = {
            name: {"predictions": 0.0, "useful": 0.0, "wasted": 0.0, "latency_ms": 0.0}
            for name in POLICIES
        }
        self._load()

    def _load(self) -> None:
        for row in self.store.rows("policy_stats", limit=10000):
            signal = row.get("signal", "")
            if signal.startswith("predict:"):
                _, policy, metric = signal.split(":", 2)
                if policy in self._stats:
                    self._stats[policy][metric] = float(row["value"])

    def record(
        self,
        policy: str,
        useful: bool,
        latency_ms: float,
        caused_pressure: bool = False,
    ) -> None:
        if policy not in self._stats:
            return
        entry = self._stats[policy]
        entry["predictions"] += 1
        entry["useful" if useful else "wasted"] += 1
        entry["latency_ms"] += max(0.0, latency_ms)
        if caused_pressure:
            entry["wasted"] += 0.5
        self._persist(policy)

    def _persist(self, policy: str) -> None:
        entry = self._stats[policy]
        for metric, value in (
            ("predictions", entry["predictions"]),
            ("useful", entry["useful"]),
            ("wasted", entry["wasted"]),
            ("latency_ms", entry["latency_ms"] / max(1.0, entry["predictions"])),
        ):
            self.store.insert(
                "policy_stats", version="predict-v1",
                signal=f"predict:{policy}:{metric}", value=float(value),
                samples=int(entry["predictions"]), updated_at=utc_now(),
            )

    def threshold(self, policy: str) -> float:
        entry = self._stats.get(policy, self._stats["rule"])
        total = entry["predictions"]
        if total < 5:
            return self.base_threshold
        waste = entry["wasted"] / max(1.0, entry["useful"] + entry["wasted"])
        adjustment = self.settings.feedback_learning_rate * (waste - 0.5)
        return max(0.3, min(0.95, self.base_threshold - adjustment))

    def select_policy(self, context: dict[str, Any] | None = None) -> str:
        if not self.settings.predictive_adaptation_enabled:
            return "rule"
        context = context or {}
        if context.get("has_history") and self._stats["historical"]["predictions"] >= 5:
            return "historical"
        if context.get("task_aware") and self._stats["task_aware"]["predictions"] >= 5:
            return "task_aware"
        return "rule"

    def statistics(self) -> dict[str, Any]:
        result = {}
        for policy, entry in self._stats.items():
            total = max(1.0, entry["predictions"])
            result[policy] = {
                "predictions": int(entry["predictions"]),
                "useful_ratio": round(entry["useful"] / total, 6),
                "wasted_ratio": round(entry["wasted"] / total, 6),
                "avg_latency_ms": round(entry["latency_ms"] / total, 3),
                "threshold": round(self.threshold(policy), 6),
            }
        return {"policies": result}
