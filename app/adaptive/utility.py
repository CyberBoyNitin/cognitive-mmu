"""Explainable memory utility scoring with separated signals."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..core.config import Settings

DEFAULT_WEIGHTS = {
    "access_popularity": 1.0,
    "semantic_relevance": 1.4,
    "task_contribution": 1.6,
    "evidence_reliability": 1.2,
    "resource_efficiency": 0.5,
}


@dataclass
class UtilityScore:
    memory_id: str
    value: float
    components: dict[str, float]
    weights: dict[str, float]
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id, "value": round(self.value, 6),
            "components": {k: round(v, 6) for k, v in self.components.items()},
            "weights": dict(self.weights), "reasons": self.reasons,
            "calibrated_probability": False,
        }


class UtilityScoringEngine:
    """Ranking/explainability score, not a learned truth value."""

    def __init__(self, settings: Settings | None = None, weights: dict[str, float] | None = None) -> None:
        self.settings = settings or Settings()
        self.weights = dict(DEFAULT_WEIGHTS)
        if weights:
            self.weights.update(weights)

    def score(self, memory_id: str, signals: dict[str, float]) -> UtilityScore:
        components = {
            "access_popularity": clamp(signals.get("access_popularity", 0)),
            "semantic_relevance": clamp(signals.get("semantic_relevance", 0)),
            "task_contribution": clamp(signals.get("task_contribution", 0)),
            "evidence_reliability": clamp(signals.get("evidence_reliability", 0)),
            "resource_efficiency": clamp(signals.get("resource_efficiency", 0)),
        }
        value = sum(self.weights[k] * components[k] for k in self.weights)
        value /= max(1e-9, sum(self.weights.values()))
        reasons = [
            f"{name}={value:.2f}" for name, value in sorted(components.items())
        ]
        return UtilityScore(memory_id, value, components, dict(self.weights), reasons)

    def compare(self, scores: list[UtilityScore]) -> list[UtilityScore]:
        return sorted(scores, key=lambda s: (-s.value, s.memory_id))


def clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
