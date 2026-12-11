"""Resource-aware revalidation scheduling."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore
from .temporal import TemporalValidityEngine

STATUS_OPEN = {"PENDING", "DUE"}


class RevalidationScheduler:
    def __init__(
        self, store: LifecycleStore, settings: Settings | None = None,
        temporal: TemporalValidityEngine | None = None,
    ) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.temporal = temporal or TemporalValidityEngine(self.settings)

    def priority(self, memory: dict[str, Any]) -> float:
        info = self.temporal.classify(memory)
        age_factor = min(1.0, info["ttl_hours"] / max(1.0, self.settings.default_memory_ttl_hours))
        usage = float(memory.get("metadata", {}).get("access_count", 0))
        usage_factor = min(1.0, usage / 10.0)
        risk = 0.3 if memory.get("verification_status") in {"CONFLICTED", "OUTDATED"} else 0.0
        return round(0.4 * age_factor + 0.3 * usage_factor + 0.3 + risk, 6)

    def schedule(self, memory: dict[str, Any], reason: str = "manual") -> dict[str, Any]:
        hours = self.settings.revalidation_interval_hours
        if self.temporal.is_expired(memory):
            hours = 1.0
        due = (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat()
        record = {
            "memory_id": memory["memory_id"],
            "priority": self.priority(memory), "due_at": due,
            "reason": reason, "attempts": 0, "status": "PENDING",
        }
        self.store.insert("revalidation_schedule", **record)
        return record

    def due(self, limit: int | None = None) -> list[dict[str, Any]]:
        rows = self.store.rows("revalidation_schedule", limit=10000)
        now = utc_now()
        due = [r for r in rows if r["status"] in STATUS_OPEN and r["due_at"] <= now]
        due.sort(key=lambda r: (-r["priority"], r["due_at"]))
        return due[:limit or self.settings.max_verifications_per_batch]

    def mark_done(self, memory_id: str) -> bool:
        return self.store.update(
            "revalidation_schedule", "memory_id", memory_id,
            status="COMPLETED", attempts=1,
        )

    def statistics(self) -> dict[str, Any]:
        rows = self.store.rows("revalidation_schedule", limit=10000)
        return {
            "scheduled": len(rows),
            "pending": sum(1 for r in rows if r["status"] in STATUS_OPEN),
            "completed": sum(1 for r in rows if r["status"] == "COMPLETED"),
        }
