"""Verification telemetry events and statistics."""
from __future__ import annotations

from collections import Counter
from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore

EVENT_TYPES = {
    "MEMORY_VERIFICATION_STARTED", "MEMORY_VERIFICATION_COMPLETED",
    "MEMORY_VERIFICATION_FAILED", "MEMORY_MARKED_OUTDATED",
    "MEMORY_CONTRADICTION_FOUND", "MEMORY_QUARANTINED", "MEMORY_REVALIDATED",
    "MEMORY_RESTORED", "MEMORY_REJECTED", "EVIDENCE_REFERENCE_INVALID",
    "TRUST_POLICY_APPLIED",
}
_SENSITIVE = {"content", "text", "payload", "preview", "secret", "token"}


class VerificationTelemetry:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()

    def emit(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        if event_type not in EVENT_TYPES:
            raise ValueError(f"Unknown verification event: {event_type}")
        record = {
            "event_type": event_type,
            "payload_json": {
                k: v for k, v in payload.items() if k.lower() not in _SENSITIVE
            },
            "timestamp": utc_now(),
        }
        self.store.insert("verification_events", **record)
        return record

    def list(self, event_type: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        return self.store.rows(
            "verification_events", {"event_type": event_type} if event_type else None,
            "id DESC", limit,
        )

    def stats(self) -> dict[str, Any]:
        rows = self.list(limit=10000)
        by_type = Counter(row["event_type"] for row in rows)
        completed = by_type["MEMORY_VERIFICATION_COMPLETED"]
        failed = by_type["MEMORY_VERIFICATION_FAILED"]
        return {
            "total": len(rows), "by_type": dict(sorted(by_type.items())),
            "verification_success_rate": completed / max(1, completed + failed),
            "quarantine_frequency": by_type["MEMORY_QUARANTINED"],
            "stale_detected": by_type["MEMORY_MARKED_OUTDATED"],
            "note": "Activity volume is not a quality metric.",
        }
