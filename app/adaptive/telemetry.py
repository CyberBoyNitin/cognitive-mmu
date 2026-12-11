"""Unified persistent telemetry for memory-management events."""
from __future__ import annotations

from collections import Counter
from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore

EVENT_TYPES = {
    "PAGE_CREATED", "PAGE_ACCESSED", "PAGE_RETRIEVED", "PAGE_NOT_FOUND",
    "PAGE_PREFETCHED", "PREFETCH_USEFUL", "PREFETCH_WASTED", "PAGE_EVICTED",
    "CACHE_HIT", "CACHE_MISS", "MEMORY_CONSOLIDATED", "MEMORY_UPDATED",
    "RETRIEVAL_FAILED", "TASK_COMPLETED", "TASK_FAILED", "TASK_INTERRUPTED",
    "TASK_RESUMED",
}
_SENSITIVE_KEYS = {"content", "text", "payload", "raw", "secret", "token", "password"}


class TelemetryEngine:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.session_id = ""
        self.task_id = ""
        self.policy_version = "v0.7-baseline"

    def bind(self, session_id: str, task_id: str, policy_version: str | None = None) -> None:
        self.session_id = session_id
        self.task_id = task_id
        if policy_version:
            self.policy_version = policy_version

    @staticmethod
    def _sanitize(payload: dict[str, Any]) -> dict[str, Any]:
        return {
            key: value for key, value in payload.items()
            if key.lower() not in _SENSITIVE_KEYS
        }

    def emit(
        self,
        operation: str,
        *,
        memory_id: str = "",
        latency_ms: float = 0.0,
        resource_bytes: int = 0,
        outcome: str = "",
        policy_version: str | None = None,
        **payload: Any,
    ) -> dict[str, Any]:
        event = {
            "event_id": f"TEL_{self.store.next_sequence('telemetry_event'):06d}",
            "timestamp": utc_now(),
            "session_id": self.session_id,
            "task_id": self.task_id,
            "memory_id": memory_id,
            "operation": operation,
            "resource_bytes": int(resource_bytes),
            "latency_ms": round(float(latency_ms), 3),
            "outcome": outcome,
            "policy_version": policy_version or self.policy_version,
            "payload_json": self._sanitize(payload),
        }
        self.store.insert("telemetry_events", **event)
        return event

    def query(
        self,
        operation: str | None = None,
        task_id: str | None = None,
        session_id: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        where = {}
        if operation:
            where["operation"] = operation
        if task_id:
            where["task_id"] = task_id
        if session_id:
            where["session_id"] = session_id
        return self.store.rows(
            "telemetry_events", where or None, "timestamp DESC",
            limit or self.settings.telemetry_max_events,
        )

    def stats(self) -> dict[str, Any]:
        rows = self.query(limit=self.settings.telemetry_max_events)
        by_operation = Counter(row["operation"] for row in rows)
        by_outcome = Counter(row["outcome"] for row in rows if row["outcome"])
        latencies = [row["latency_ms"] for row in rows]
        return {
            "total": len(rows),
            "by_operation": dict(sorted(by_operation.items())),
            "by_outcome": dict(sorted(by_outcome.items())),
            "avg_latency_ms": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
            "bytes_tracked": sum(row["resource_bytes"] for row in rows),
        }

    def apply_retention(self) -> int:
        from datetime import datetime, timezone
        import time

        cutoff = time.time() - self.settings.telemetry_retention_days * 86400
        removed = 0
        for row in self.query(limit=self.settings.telemetry_max_events):
            try:
                parsed = datetime.fromisoformat(row["timestamp"])
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                if parsed.timestamp() < cutoff:
                    removed += int(self.store.delete("telemetry_events", "event_id", row["event_id"]))
            except (ValueError, TypeError):
                continue
        return removed
