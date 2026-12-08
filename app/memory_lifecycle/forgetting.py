"""Selective forgetting, archival and reversible state transitions (v0.4)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from ..core.config import Settings
from ..memory.page import utc_now
from .store import LifecycleStore

ACTIONS = {
    "KEEP_ACTIVE", "MOVE_TO_L2", "MOVE_TO_L3", "ARCHIVE",
    "MARK_DORMANT", "EXPIRE", "QUARANTINE", "DELETE",
}


@dataclass
class ForgettingDecision:
    action: str
    utility: float
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action, "utility": round(self.utility, 6), "reasons": self.reasons}


class SelectiveForgetting:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()

    def calculate_utility(self, signals: dict[str, float]) -> float:
        positive = (
            0.35 * signals.get("relevance", 0.0)
            + 0.25 * signals.get("reuse", 0.0)
            + 0.20 * signals.get("evidence", 0.0)
            + 0.20 * signals.get("recency", 0.0)
        )
        negative = (
            0.30 * signals.get("staleness", 0.0)
            + 0.40 * signals.get("privacy_risk", 0.0)
            + 0.20 * signals.get("contradiction_risk", 0.0)
        )
        return max(0.0, min(1.0, positive - negative))

    def decide(self, signals: dict[str, float], explicit_delete: bool = False) -> ForgettingDecision:
        reasons: list[str] = []
        utility = self.calculate_utility(signals)
        if explicit_delete:
            return ForgettingDecision("DELETE", utility, ["explicit deletion request"])
        if signals.get("privacy_risk", 0.0) >= 0.8:
            return ForgettingDecision("QUARANTINE", utility, ["privacy risk"])
        if not self.settings.enable_selective_forgetting:
            return ForgettingDecision("KEEP_ACTIVE", utility, ["forgetting disabled"])
        if signals.get("expired"):
            return ForgettingDecision("EXPIRE", utility, ["expired"])
        if signals.get("superseded"):
            return ForgettingDecision("MARK_DORMANT", utility, ["superseded"])
        if utility < 0.15:
            reasons.append("low utility")
            action = "ARCHIVE" if signals.get("retain_payload", True) else "DELETE"
            return ForgettingDecision(action, utility, reasons)
        if utility < 0.35:
            return ForgettingDecision("MOVE_TO_L3", utility, ["moderate low utility"])
        if utility < 0.55:
            return ForgettingDecision("MOVE_TO_L2", utility, ["occasionally useful"])
        return ForgettingDecision("KEEP_ACTIVE", utility, ["useful"])

    def archive(self, memory_id: str, reason: str = "") -> bool:
        updated = self.store.update(
            "memory_states", "memory_id", memory_id,
            lifecycle_state="DORMANT", updated_at=utc_now(),
        )
        if updated:
            self.store.audit(
                "MEMORY_ARCHIVED", {"memory_id": memory_id, "reason": reason}, utc_now()
            )
        return updated

    def expire(self, memory_id: str) -> bool:
        updated = self.store.update(
            "memory_states", "memory_id", memory_id,
            lifecycle_state="EXPIRED", updated_at=utc_now(),
        )
        if updated:
            self.store.audit("MEMORY_EXPIRED", {"memory_id": memory_id}, utc_now())
        return updated

    def restore(self, memory_id: str, state: str = "ACTIVE") -> bool:
        if not self.settings.memory_rollback_enabled:
            return False
        updated = self.store.update(
            "memory_states", "memory_id", memory_id,
            lifecycle_state=state, updated_at=utc_now(),
        )
        if updated:
            self.store.audit("MEMORY_RESTORED", {"memory_id": memory_id, "state": state}, utc_now())
        return updated

    def delete(
        self,
        memory_id: str,
        *,
        dependents: list[str] | None = None,
        on_kv_invalidation: Callable[[list[str]], None] | None = None,
        reason: str = "",
    ) -> bool:
        """Remove from active retrieval and propagate to dependents/indexes."""
        affected = list(dict.fromkeys([memory_id, *(dependents or [])]))
        for affected_id in affected:
            self.store.update(
                "memory_states", "memory_id", affected_id,
                lifecycle_state="DELETED", updated_at=utc_now(),
            )
        if on_kv_invalidation:
            try:
                on_kv_invalidation(affected)
            except Exception as exc:
                self.store.audit(
                    "KV_INVALIDATION_FAILED",
                    {"memory_ids": affected, "error": str(exc)},
                    utc_now(),
                )
        # Minimal audit: do not retain deleted payload content in logs.
        self.store.audit(
            "MEMORY_FORGOTTEN",
            {"memory_ids": affected, "reason": reason, "payload_retained": False},
            utc_now(),
        )
        return True
