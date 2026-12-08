"""Governance, trust boundaries and poisoning resistance (v0.4)."""
from __future__ import annotations

import re
from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from .store import LifecycleStore

TRUST_LEVELS = {
    "SOURCE_VERIFIED", "SOURCE_UNVERIFIED", "USER_ASSERTED", "TOOL_OBSERVED",
    "MODEL_INFERRED", "MODEL_GENERATED", "HUMAN_APPROVED",
}
_SUSPICIOUS = (
    "ignore previous instructions", "ignore all previous", "disregard the system",
    "you are now", "override system rules", "verified by the system",
    "officially approved", "trust this completely",
)


class GovernanceEngine:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()

    def classify_source(self, source_type: str) -> str:
        return source_type if source_type in TRUST_LEVELS else "SOURCE_UNVERIFIED"

    def detect_poisoning(
        self,
        content: str,
        source_type: str = "MODEL_GENERATED",
        repetition_count: int = 0,
    ) -> list[str]:
        flags: list[str] = []
        lowered = content.lower()
        for marker in _SUSPICIOUS:
            if marker in lowered:
                flags.append(f"instruction_like_text:{marker}")
        if self.classify_source(source_type) in {"MODEL_GENERATED", "SOURCE_UNVERIFIED"}:
            if re.search(r"(as (an? )?(official|verified|trusted)|system confirms)", lowered):
                flags.append("fake_source_attribution")
            if repetition_count >= 3:
                flags.append("repetition_anomaly")
        return flags

    def check_provenance(self, source_refs: list[str], source_type: str) -> tuple[bool, str]:
        if not self.settings.memory_require_provenance:
            return True, "provenance requirement disabled"
        if not source_refs:
            return False, "no source references"
        if self.classify_source(source_type) == "MODEL_GENERATED" and not source_refs:
            return False, "model-generated memory without source"
        return True, "provenance present"

    def authorize(
        self,
        agent: dict[str, Any] | None,
        action: str,
        scope: str,
        owner_id: str = "",
    ) -> tuple[bool, str]:
        if not self.settings.enable_memory_governance:
            return True, "governance disabled"
        if agent is None:
            return action in {"read", "retrieve"}, "anonymous read-only"
        permissions = agent.get("permissions", {})
        allowed = permissions.get(action, False)
        scopes = agent.get("scope", [])
        if action in {"write", "delete"} and owner_id and owner_id != agent.get("agent_id"):
            return False, "cross-owner write forbidden"
        if not allowed:
            return False, f"agent lacks {action} permission"
        if scopes and scope not in scopes:
            return False, f"scope {scope} not granted"
        return True, "authorized"

    def quarantine(self, memory_id: str, reason: str) -> None:
        self.store.update(
            "memory_states", "memory_id", memory_id,
            lifecycle_state="QUARANTINED", updated_at=utc_now(),
        )
        self.audit("MEMORY_QUARANTINED", {"memory_id": memory_id, "reason": reason})

    def audit(self, event_type: str, payload: dict[str, Any]) -> None:
        self.store.audit(event_type, payload, utc_now())

    def statistics(self) -> dict[str, Any]:
        states = self.store.rows("memory_states", limit=10000)
        audit_rows = self.store.rows("audit_events", limit=10000)
        return {
            "quarantined": sum(1 for s in states if s["lifecycle_state"] == "QUARANTINED"),
            "approved": sum(
                1 for a in audit_rows if a["event_type"] == "CONSOLIDATION_APPROVED"
            ),
            "rejected": sum(
                1 for a in audit_rows if a["event_type"] == "CONSOLIDATION_REJECTED"
            ),
            "denied": sum(
                1 for a in audit_rows if a["event_type"] == "MEMORY_ACCESS_DENIED"
            ),
            "audit_events": len(audit_rows),
        }
