"""Transparent consolidation scoring and separate promotion policies."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..core.config import Settings

DEFAULT_WEIGHTS = {
    "evidence_strength": 1.4, "recurrence": 1.0, "task_utility": 1.2,
    "successful_reuse": 1.3, "novelty": 0.6, "contradiction_risk": 1.5,
    "staleness": 0.7, "storage_cost": 0.3, "privacy_risk": 1.0,
}


@dataclass
class ConsolidationDecision:
    output_type: str
    utility: float
    components: dict[str, float]
    approved: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_type": self.output_type, "utility": round(self.utility, 6),
            "components": {k: round(v, 6) for k, v in self.components.items()},
            "approved": self.approved, "reason": self.reason,
            "calibrated_probability": False,
        }


class ConsolidationPolicy:
    """Ranking aid, not a calibrated probability or automatic promotion rule."""

    def __init__(self, settings: Settings | None = None, weights: dict[str, float] | None = None) -> None:
        self.settings = settings or Settings()
        self.weights = dict(DEFAULT_WEIGHTS)
        if weights:
            self.weights.update(weights)
        self.version = "v1"

    def evaluate(
        self,
        candidate: dict[str, Any],
        signals: dict[str, float] | None = None,
    ) -> ConsolidationDecision:
        signals = signals or {}
        output_type = candidate.get("proposed_type", "EPISODIC_SUMMARY")
        components = {
            "evidence_strength": min(1.0, max(0.0, signals.get("evidence_strength", 0.0))),
            "recurrence": min(1.0, max(0.0, signals.get("recurrence", 0.0))),
            "task_utility": min(1.0, max(0.0, signals.get("task_utility", 0.0))),
            "successful_reuse": min(1.0, max(0.0, signals.get("successful_reuse", 0.0))),
            "novelty": min(1.0, max(0.0, signals.get("novelty", 0.0))),
            "contradiction_risk": min(1.0, max(0.0, signals.get("contradiction_risk", 0.0))),
            "staleness": min(1.0, max(0.0, signals.get("staleness", 0.0))),
            "storage_cost": min(1.0, max(0.0, signals.get("storage_cost", 0.0))),
            "privacy_risk": min(1.0, max(0.0, signals.get("privacy_risk", 0.0))),
        }
        positive = sum(
            self.weights[k] * components[k] for k in
            ("evidence_strength", "recurrence", "task_utility", "successful_reuse", "novelty")
        )
        negative = sum(
            self.weights[k] * components[k] for k in
            ("contradiction_risk", "staleness", "storage_cost", "privacy_risk")
        )
        utility = max(0.0, min(1.0, positive - negative))
        thresholds = {
            "SEMANTIC_FACT": 0.60, "PROCEDURAL_SKILL": 0.75,
            "EPISODIC_SUMMARY": 0.35, "TEMPORARY_CONTEXT": 0.20,
        }
        threshold = thresholds.get(output_type, 0.5)
        approved = utility >= threshold and not component_blocked(components, output_type)
        reason = "policy_threshold_met" if approved else "policy_threshold_not_met"
        return ConsolidationDecision(output_type, utility, components, approved, reason)

    def statistics(self) -> dict[str, Any]:
        return {"weights": dict(self.weights), "version": self.version}


def component_blocked(components: dict[str, float], output_type: str) -> bool:
    if components["privacy_risk"] >= 0.8:
        return True
    if output_type == "PROCEDURAL_SKILL" and components["evidence_strength"] < 0.5:
        return True
    if components["contradiction_risk"] >= 0.8:
        return True
    return False
