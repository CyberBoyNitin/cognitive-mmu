"""Quarantine, rejection and restoration with authorization and history."""
from __future__ import annotations

from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore
from .telemetry import VerificationTelemetry
from .trust import TrustClassifier


class QuarantineManager:
    def __init__(
        self, store: LifecycleStore, settings: Settings | None = None,
        telemetry: VerificationTelemetry | None = None,
        trust: TrustClassifier | None = None,
    ) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.telemetry = telemetry or VerificationTelemetry(store, self.settings)
        self.trust = trust or TrustClassifier(store, self.settings, self.telemetry)

    def quarantine(
        self, memory_id: str, reason: str, evidence: dict[str, Any] | None = None,
        actor: str = "system",
    ) -> bool:
        if not self.trust.transition(memory_id, "QUARANTINED", reason, actor):
            return False
        self.store.insert(
            "quarantine_records",
            memory_id=memory_id, reason=reason,
            evidence_json=evidence or {}, quarantined_by=actor,
            quarantined_at=utc_now(), status="QUARANTINED",
        )
        self.telemetry.emit(
            "MEMORY_QUARANTINED",
            {"memory_id": memory_id, "reason": reason, "actor": actor},
        )
        return True

    def reject(self, memory_id: str, reason: str, actor: str = "system") -> bool:
        ok = self.trust.transition(memory_id, "REJECTED", reason, actor)
        if ok:
            self.telemetry.emit(
                "MEMORY_REJECTED", {"memory_id": memory_id, "reason": reason}
            )
        return ok

    def restore(
        self, memory_id: str, target_state: str, actor: str = "system",
        authorized: bool = True,
    ) -> bool:
        if not authorized:
            self.telemetry.emit(
                "TRUST_POLICY_APPLIED",
                {"memory_id": memory_id, "denied": "unauthorized restore"},
            )
            return False
        if target_state not in {"VERIFIED", "PARTIALLY_VERIFIED"}:
            return False
        ok = self.trust.transition(memory_id, target_state, "authorized restore", actor)
        if ok:
            self.store.update(
                "quarantine_records", "memory_id", memory_id,
                status="RESTORED", restored_at=utc_now(),
            )
            self.telemetry.emit(
                "MEMORY_RESTORED", {"memory_id": memory_id, "state": target_state}
            )
        return ok

    def list_quarantined(self) -> list[dict[str, Any]]:
        return self.store.rows("quarantine_records", limit=1000)
