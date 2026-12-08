"""Governed memory promotion lifecycle with explicit gates (v0.4)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from .store import LifecycleStore

MEMORY_STATES = [
    "OBSERVED", "CANDIDATE", "EVIDENCE_PENDING", "VALIDATED", "APPROVED",
    "CONSOLIDATED", "ACTIVE", "DORMANT", "SUPERSEDED", "EXPIRED",
    "QUARANTINED", "REJECTED", "DELETED",
]
_ALLOWED = {
    "OBSERVED": {"CANDIDATE", "REJECTED"},
    "CANDIDATE": {"EVIDENCE_PENDING", "VALIDATED", "REJECTED", "QUARANTINED"},
    "EVIDENCE_PENDING": {"VALIDATED", "REJECTED", "QUARANTINED"},
    "VALIDATED": {"APPROVED", "REJECTED", "DORMANT"},
    "APPROVED": {"CONSOLIDATED", "ACTIVE", "REJECTED"},
    "CONSOLIDATED": {"ACTIVE", "DORMANT", "SUPERSEDED"},
    "ACTIVE": {"DORMANT", "SUPERSEDED", "EXPIRED", "QUARANTINED", "DELETED"},
    "DORMANT": {"ACTIVE", "EXPIRED", "DELETED"},
    "SUPERSEDED": {"DORMANT", "DELETED"},
    "EXPIRED": {"DELETED", "DORMANT"},
    "QUARANTINED": {"VALIDATED", "REJECTED", "DELETED"},
    "REJECTED": {"DELETED"},
    "DELETED": set(),
}


@dataclass
class GateResult:
    passed: bool
    gate: str
    reason: str


class PromotionController:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()

    def evaluate(self, candidate: dict[str, Any], context: dict[str, Any] | None = None) -> tuple[bool, list[GateResult]]:
        """Run all applicable gates. Model suggestions never bypass them."""
        context = context or {}
        source_refs = candidate.get("source_refs", [])
        source_type = candidate.get("source_type", "MODEL_GENERATED")
        results = [
            GateResult(bool(source_refs) or not self.settings.memory_require_provenance,
                       "provenance", "source references present" if source_refs else "missing"),
            GateResult(bool(context.get("evidence", True)), "evidence",
                       "supporting evidence" if context.get("evidence", True) else "insufficient"),
            GateResult(not context.get("conflict", False), "conflict",
                       "no unresolved conflict" if not context.get("conflict") else "conflict present"),
            GateResult(float(context.get("utility", 0.0)) > 0, "utility",
                       "positive utility" if context.get("utility", 0.0) > 0 else "no utility"),
            GateResult(bool(context.get("scope", True)), "scope", "scope valid"),
            GateResult(
                not (self.settings.memory_require_approval_for_high_risk
                     and context.get("high_risk") and not context.get("approved")),
                "governance", "governance requirements satisfied",
            ),
            GateResult(bool(context.get("reversible", True)), "reversibility", "reversible"),
        ]
        return all(r.passed for r in results), results

    def set_state(self, memory_id: str, memory_type: str, state: str, **extra: Any) -> None:
        self.store.insert(
            "memory_states",
            memory_id=memory_id, memory_type=memory_type,
            lifecycle_state=state, scope=extra.get("scope", "session"),
            owner_id=extra.get("owner_id", ""), version=int(extra.get("version", 1)),
            updated_at=utc_now(),
        )

    def transition(self, memory_id: str, target: str, reason: str = "") -> bool:
        if target not in MEMORY_STATES:
            return False
        record = self.store.get("memory_states", "memory_id", memory_id)
        if record is None:
            return False
        current = record["lifecycle_state"]
        if target not in _ALLOWED.get(current, set()):
            self.store.audit(
                "MEMORY_ILLEGAL_TRANSITION",
                {"memory_id": memory_id, "from": current, "to": target, "reason": reason},
                utc_now(),
            )
            return False
        self.store.update(
            "memory_states", "memory_id", memory_id,
            lifecycle_state=target, updated_at=utc_now(),
        )
        self.store.audit(
            "MEMORY_LIFECYCLE_TRANSITION",
            {"memory_id": memory_id, "from": current, "to": target, "reason": reason},
            utc_now(),
        )
        return True
