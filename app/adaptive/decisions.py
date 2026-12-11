"""Decision log and human-readable explanations for adaptive actions."""
from __future__ import annotations

from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore


class DecisionInspector:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.session_id = ""
        self.task_id = ""

    def bind(self, session_id: str, task_id: str) -> None:
        self.session_id = session_id
        self.task_id = task_id

    def record(
        self,
        action: str,
        reason: str,
        alternatives: list[str] | None = None,
        estimated_cost: float = 0.0,
        expected_benefit: float = 0.0,
        confidence: float = 0.0,
        policy_version: str = "v0.7-baseline",
        **metadata: Any,
    ) -> str:
        decision_id = f"DEC_{self.store.next_sequence('memory_decision'):06d}"
        self.store.insert(
            "memory_decisions",
            decision_id=decision_id, timestamp=utc_now(),
            session_id=self.session_id, task_id=self.task_id,
            action=action, policy_version=policy_version, reason=reason,
            alternatives_json=alternatives or [], estimated_cost=estimated_cost,
            actual_cost=-1, expected_benefit=expected_benefit,
            actual_outcome="", confidence=confidence, improved=-1,
            payload_json=metadata,
        )
        return decision_id

    def update_outcome(
        self, decision_id: str, actual_cost: float, outcome: str, improved: bool | None
    ) -> bool:
        return self.store.update(
            "memory_decisions", "decision_id", decision_id,
            actual_cost=round(float(actual_cost), 3), actual_outcome=outcome,
            improved=int(improved) if improved is not None else -1,
        )

    def get(self, decision_id: str) -> dict[str, Any] | None:
        return self.store.get("memory_decisions", "decision_id", decision_id)

    def list(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.store.rows("memory_decisions", order="timestamp DESC", limit=limit)

    def explain(self, decision_id: str) -> str:
        row = self.get(decision_id)
        if row is None:
            return f"Unknown decision: {decision_id}"
        improved = row["improved"]
        outcome = {
            1: "improved performance", 0: "no improvement", -1: "not measured"
        }.get(improved, "unknown")
        return "\n".join(
            [
                f"Decision: {row['action']} ({row['decision_id']})",
                f"Policy: {row['policy_version']}",
                f"Reason: {row['reason']}",
                f"Alternatives: {', '.join(row.get('alternatives', [])) or '(none)'}",
                f"Estimated cost: {row['estimated_cost']} | Actual cost: {row['actual_cost']}",
                f"Expected benefit: {row['expected_benefit']} | Outcome: {outcome}",
                f"Confidence: {row['confidence']}",
                f"Actual outcome detail: {row['actual_outcome'] or '(pending)'}",
            ]
        )
