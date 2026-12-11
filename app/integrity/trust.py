"""Explicit trust state machine with recorded transitions."""
from __future__ import annotations

from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore
from .telemetry import VerificationTelemetry

ALLOWED = {
    "UNVERIFIED": {
        "VERIFIED", "PARTIALLY_VERIFIED", "OUTDATED", "CONFLICTED",
        "QUARANTINED", "REJECTED",
    },
    "PARTIALLY_VERIFIED": {"VERIFIED", "UNVERIFIED", "OUTDATED", "CONFLICTED",
                            "QUARANTINED", "REJECTED"},
    "VERIFIED": {"PARTIALLY_VERIFIED", "OUTDATED", "CONFLICTED", "QUARANTINED"},
    "OUTDATED": {"VERIFIED", "PARTIALLY_VERIFIED", "QUARANTINED", "REJECTED"},
    "CONFLICTED": {"VERIFIED", "PARTIALLY_VERIFIED", "QUARANTINED", "REJECTED"},
    "QUARANTINED": {"VERIFIED", "PARTIALLY_VERIFIED", "REJECTED"},
    "REJECTED": set(),
}


class TrustClassifier:
    def __init__(
        self, store: LifecycleStore, settings: Settings | None = None,
        telemetry: VerificationTelemetry | None = None,
    ) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.telemetry = telemetry or VerificationTelemetry(store, self.settings)
        self.policy_version = "trust-v1"

    def current(self, memory_id: str) -> str:
        row = self.store.get("integrity_memories", "memory_id", memory_id)
        return row["verification_status"] if row else "UNVERIFIED"

    def transition(
        self, memory_id: str, to_state: str, reason: str, actor: str = "system"
    ) -> bool:
        if to_state not in ALLOWED:
            return False
        current = self.current(memory_id)
        if to_state not in ALLOWED[current]:
            self.telemetry.emit(
                "TRUST_POLICY_APPLIED",
                {"memory_id": memory_id, "rejected_transition": f"{current}->{to_state}"},
            )
            return False
        self.store.update(
            "integrity_memories", "memory_id", memory_id,
            verification_status=to_state,
        )
        self.store.insert(
            "trust_transitions",
            memory_id=memory_id, from_state=current, to_state=to_state,
            reason=reason, actor=actor, policy_version=self.policy_version,
            timestamp=utc_now(),
        )
        return True

    def history(self, memory_id: str) -> list[dict[str, Any]]:
        return self.store.rows(
            "trust_transitions", {"memory_id": memory_id}, "id DESC", 200
        )
