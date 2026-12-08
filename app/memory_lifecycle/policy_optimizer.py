"""Statistical memory-policy adaptation (no model weight updates)."""
from __future__ import annotations

from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from .store import LifecycleStore

SIGNALS = (
    "task_utility", "evidence_quality", "recurrence", "successful_reuse",
    "source_reliability", "retrieval_cost", "storage_cost", "token_cost",
    "staleness", "contradiction_risk", "privacy_risk",
)


class PolicyOptimizer:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.version = "v1"
        self.weights = {
            "task_utility": 1.0, "evidence_quality": 1.0, "recurrence": 0.8,
            "successful_reuse": 1.0, "source_reliability": 1.0,
            "retrieval_cost": 0.4, "storage_cost": 0.3, "token_cost": 0.4,
            "staleness": 0.6, "contradiction_risk": 1.2, "privacy_risk": 1.5,
        }
        self.observations = 0

    def record_outcome(self, signal: str, success: bool, magnitude: float = 1.0) -> None:
        if signal not in SIGNALS:
            return
        delta = 0.01 * magnitude * (1 if success else -1)
        self.weights[signal] = max(0.0, round(self.weights[signal] + delta, 6))
        self.observations += 1
        if self.observations % 10 == 0:
            self.version = f"v{int(self.version[1:]) + 1}"
            self.store.audit(
                "MEMORY_POLICY_UPDATED",
                {"version": self.version, "weights": dict(self.weights)},
                utc_now(),
            )

    def score(self, signals: dict[str, float]) -> tuple[float, dict[str, float]]:
        components = {name: float(signals.get(name, 0.0)) for name in SIGNALS}
        positive = sum(
            self.weights[name] * components[name] for name in
            ("task_utility", "evidence_quality", "recurrence", "successful_reuse", "source_reliability")
        )
        negative = sum(
            self.weights[name] * components[name] for name in
            ("retrieval_cost", "storage_cost", "token_cost", "staleness",
             "contradiction_risk", "privacy_risk")
        )
        return positive - negative, components

    def reset(self) -> None:
        self.observations = 0
        self.version = "v1"
        self.store.audit("MEMORY_POLICY_RESET", {"version": self.version}, utc_now())

    def statistics(self) -> dict[str, Any]:
        return {
            "version": self.version, "observations": self.observations,
            "weights": dict(self.weights),
            "note": "Statistical policy updates only; no model fine-tuning.",
        }
