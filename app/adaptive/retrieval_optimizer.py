"""Learned retrieval strategy selection with a deterministic baseline."""
from __future__ import annotations

from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore

STRATEGIES = ("hybrid", "bm25", "dense", "temporal", "graph", "multimodal", "rerank")


class RetrievalOptimizer:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.baseline = "hybrid"
        self._stats: dict[str, dict[str, float]] = {
            name: {"success": 0.0, "samples": 0.0, "latency_ms": 0.0}
            for name in STRATEGIES
        }
        self._load()

    def _load(self) -> None:
        for row in self.store.rows("policy_stats", limit=10000):
            signal = row.get("signal", "")
            if signal.startswith("retrieval:"):
                _, strategy, metric = signal.split(":", 2)
                if strategy in self._stats:
                    self._stats[strategy][metric] = float(row["value"])

    def record(
        self, strategy: str, success: bool, latency_ms: float, relevance: float
    ) -> None:
        if strategy not in self._stats:
            return
        entry = self._stats[strategy]
        entry["samples"] += 1
        entry["success"] += float(success)
        entry["latency_ms"] += max(0.0, latency_ms)
        self._persist(strategy)

    def _persist(self, strategy: str) -> None:
        entry = self._stats[strategy]
        samples = max(1.0, entry["samples"])
        for metric, value in (
            ("hit_rate", entry["success"] / samples),
            ("avg_latency_ms", entry["latency_ms"] / samples),
            ("samples", entry["samples"]),
        ):
            self.store.insert(
                "policy_stats",
                version="retrieval-v1",
                signal=f"retrieval:{strategy}:{metric}",
                value=float(value),
                samples=int(entry["samples"]),
                updated_at=utc_now(),
            )

    def select(self, query: str, context: dict[str, Any] | None = None) -> str:
        """Deterministic utility choice; falls back to baseline when unproven."""
        if not self.settings.retrieval_adaptation_enabled:
            return self.baseline
        context = context or {}
        best = self.baseline
        best_score = -1.0
        for strategy, stats in self._stats.items():
            if stats["samples"] < 3:
                continue
            hit_rate = stats["success"] / max(1.0, stats["samples"])
            latency = stats["latency_ms"] / max(1.0, stats["samples"])
            score = hit_rate - latency / 10000.0
            if context.get("temporal") and strategy in {"temporal", "hybrid"}:
                score += 0.05
            if context.get("multimodal") and strategy in {"multimodal", "hybrid"}:
                score += 0.05
            if score > best_score:
                best_score = score
                best = strategy
        return best

    def statistics(self) -> dict[str, Any]:
        result = {}
        for strategy, stats in self._stats.items():
            samples = max(1.0, stats["samples"])
            result[strategy] = {
                "samples": int(stats["samples"]),
                "hit_rate": round(stats["success"] / samples, 6),
                "avg_latency_ms": round(stats["latency_ms"] / samples, 3),
            }
        return {"baseline": self.baseline, "strategies": result}
