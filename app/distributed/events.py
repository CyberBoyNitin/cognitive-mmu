"""Idempotent event log for distributed memory operations."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore

EVENT_TYPES = {
    "AGENT_REGISTERED", "MEMORY_PUBLISHED", "MEMORY_SHARED", "MEMORY_UPDATED",
    "MEMORY_REVOKED", "MEMORY_SYNC_STARTED", "MEMORY_SYNC_COMPLETED",
    "MEMORY_SYNC_FAILED", "MEMORY_CONFLICT_DETECTED", "MEMORY_CONFLICT_RESOLVED",
    "DISTRIBUTED_RETRIEVAL_STARTED", "DISTRIBUTED_RETRIEVAL_COMPLETED",
}


class DistributedEventStore:
    def __init__(self, store: LifecycleStore) -> None:
        self.store = store

    @staticmethod
    def key(event_type: str, payload: dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(f"{event_type}|{canonical}".encode()).hexdigest()[:20]

    def emit(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        if event_type not in EVENT_TYPES:
            raise ValueError(f"Unsupported distributed event: {event_type}")
        idempotency_key = self.key(event_type, payload)
        existing = self.store.rows(
            "dist_events", {"idempotency_key": idempotency_key}, limit=1
        )
        if existing:
            return {**existing[0], "duplicate": True}
        record = {
            "event_type": event_type,
            "payload_json": payload,
            "timestamp": utc_now(),
            "idempotency_key": idempotency_key,
        }
        self.store.insert("dist_events", **record)
        return {**record, "duplicate": False}

    def list(self, event_type: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        return self.store.rows(
            "dist_events", {"event_type": event_type} if event_type else None,
            "id DESC", limit,
        )

    def statistics(self) -> dict[str, Any]:
        rows = self.list(limit=10000)
        by_type: dict[str, int] = {}
        for row in rows:
            by_type[row["event_type"]] = by_type.get(row["event_type"], 0) + 1
        return {"total": len(rows), "by_type": by_type}
