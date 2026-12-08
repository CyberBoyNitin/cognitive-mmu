"""Append-oriented experience ledger for governed memory (v0.4)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from .store import LifecycleStore

EVENT_TYPES = {
    "USER_MESSAGE", "ASSISTANT_RESPONSE", "TASK_STARTED", "TASK_COMPLETED",
    "TASK_FAILED", "TOOL_CALL", "TOOL_RESULT", "USER_CORRECTION",
    "FACT_DISCOVERED", "FACT_UPDATED", "PROCEDURE_EXECUTED", "PROCEDURE_VALIDATED",
    "MEMORY_RETRIEVED", "MEMORY_CONSOLIDATED", "MEMORY_FORGOTTEN",
}


@dataclass
class MemoryEvent:
    event_id: str
    event_type: str
    content: str
    session_id: str
    task_id: str
    agent_id: str = "agent"
    tenant_id: str = "default"
    source_reference: str = ""
    timestamp: str = field(default_factory=utc_now)
    privacy_class: str = "internal"
    metadata: dict[str, Any] = field(default_factory=dict)
    integrity_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "content": self.content,
            "session_id": self.session_id,
            "task_id": self.task_id,
            "agent_id": self.agent_id,
            "tenant_id": self.tenant_id,
            "source_reference": self.source_reference,
            "timestamp": self.timestamp,
            "privacy_class": self.privacy_class,
            "metadata": self.metadata,
            "integrity_hash": self.integrity_hash,
        }


class EventStore:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()

    @staticmethod
    def _hash(event: MemoryEvent) -> str:
        import hashlib

        payload = json.dumps(
            {
                key: value for key, value in event.to_dict().items()
                if key != "integrity_hash"
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def append_event(
        self,
        event_type: str,
        content: str,
        session_id: str,
        task_id: str,
        *,
        agent_id: str = "agent",
        tenant_id: str = "default",
        source_reference: str = "",
        privacy_class: str = "internal",
        metadata: dict[str, Any] | None = None,
    ) -> MemoryEvent:
        if not self.settings.enable_event_ledger:
            raise RuntimeError("event ledger disabled")
        event = MemoryEvent(
            event_id=f"EVT_{self.store.next_sequence('memory_event'):06d}",
            event_type=event_type,
            content=content,
            session_id=session_id,
            task_id=task_id,
            agent_id=agent_id,
            tenant_id=tenant_id,
            source_reference=source_reference,
            privacy_class=privacy_class,
            metadata=metadata or {},
        )
        event.integrity_hash = self._hash(event)
        self.store.insert(
            "memory_events",
            event_id=event.event_id,
            session_id=event.session_id,
            task_id=event.task_id,
            agent_id=event.agent_id,
            tenant_id=event.tenant_id,
            event_type=event.event_type,
            content_reference=event.content,
            source_reference=event.source_reference,
            timestamp=event.timestamp,
            privacy_class=event.privacy_class,
            integrity_hash=event.integrity_hash,
            payload_json={},
            metadata_json=event.metadata,
        )
        self.store.audit(
            "MEMORY_EVENT_RECORDED",
            {
                "event_id": event.event_id, "event_type": event_type,
                "session_id": session_id, "task_id": task_id,
                "privacy_class": privacy_class,
            },
            utc_now(),
        )
        return event

    def get_event(self, event_id: str) -> dict[str, Any] | None:
        return self.store.get("memory_events", "event_id", event_id)

    def query_events(
        self,
        event_type: str | None = None,
        session_id: str | None = None,
        task_id: str | None = None,
        agent_id: str | None = None,
        tenant_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        where = {}
        for key, value in (
            ("event_type", event_type), ("session_id", session_id),
            ("task_id", task_id), ("agent_id", agent_id), ("tenant_id", tenant_id),
        ):
            if value:
                where[key] = value
        return self.store.rows("memory_events", where, "timestamp DESC", limit)

    def get_session_events(self, session_id: str) -> list[dict[str, Any]]:
        return self.query_events(session_id=session_id, limit=1000)

    def get_task_events(self, task_id: str) -> list[dict[str, Any]]:
        return self.query_events(task_id=task_id, limit=1000)

    def get_events_by_entity(self, entity: str) -> list[dict[str, Any]]:
        rows = self.query_events(limit=1000)
        return [
            row for row in rows
            if entity.lower() in row.get("content_reference", "").lower()
            or entity.lower() in str(row.get("metadata", {})).lower()
        ]

    def export_event_history(self, session_id: str | None = None) -> str:
        rows = self.query_events(session_id=session_id, limit=10000)
        return json.dumps(rows, indent=2, ensure_ascii=False)

    def apply_retention_policy(self, retention_hours: float = 24.0) -> int:
        """Delete only expired *sensitive* events; ordinary history is retained."""
        from datetime import datetime, timezone
        import time

        cutoff = time.time() - retention_hours * 3600
        removed = 0
        for row in self.store.rows("memory_events", limit=10000):
            if row.get("privacy_class") not in {"sensitive", "restricted"}:
                continue
            try:
                parsed = datetime.fromisoformat(row["timestamp"])
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                expired = parsed.timestamp() < cutoff
            except (ValueError, TypeError):
                expired = False
            if expired and self.store.delete("memory_events", "event_id", row["event_id"]):
                removed += 1
        return removed
