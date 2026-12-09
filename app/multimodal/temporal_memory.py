"""Temporal memory: distinct timestamp classes and interval retrieval."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore
from .evidence import EvidenceUnit

TIMESTAMP_TYPES = {
    "EVENT_TIME", "CAPTURE_TIME", "INGESTION_TIME", "OBSERVATION_TIME", "TRANSCRIPTION_TIME",
}


class TemporalMemory:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()

    @staticmethod
    def _iso(timestamp: str) -> float:
        try:
            parsed = datetime.fromisoformat(timestamp)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.timestamp()
        except (ValueError, TypeError):
            return 0.0

    def record_event(
        self,
        evidence: EvidenceUnit,
        label: str,
        *,
        event_time: str = "",
        capture_time: str = "",
        observation_time: str = "",
        transcription_time: str = "",
    ) -> dict[str, Any]:
        payload = {
            "evidence_id": evidence.evidence_id,
            "asset_id": evidence.asset_id,
            "label": label,
            "media_start": evidence.timestamp_start,
            "media_end": evidence.timestamp_end,
            "event_time": event_time or capture_time or "",
            "capture_time": capture_time,
            "ingestion_time": evidence.created_at,
            "observation_time": observation_time or evidence.created_at,
            "transcription_time": transcription_time,
            "source_hash": evidence.source_hash,
        }
        self.store.insert(
            "multimodal_events",
            event_type="TEMPORAL_EVENT", payload_json=payload, timestamp=utc_now(),
        )
        return payload

    def get_timeline(self, asset_id: str | None = None) -> list[dict[str, Any]]:
        rows = self.store.rows("multimodal_events", {"event_type": "TEMPORAL_EVENT"}, limit=5000)
        events = [r["payload"] for r in rows]
        if asset_id:
            events = [e for e in events if e.get("asset_id") == asset_id]
        return sorted(events, key=lambda e: (float(e.get("media_start", -1)), e.get("evidence_id", "")))

    def query_range(
        self, start: float, end: float, asset_id: str | None = None
    ) -> list[dict[str, Any]]:
        return [
            event for event in self.get_timeline(asset_id)
            if float(event.get("media_start", -1)) <= end
            and float(event.get("media_end", -1)) >= start
        ]

    def detect_conflicts(self, label: str) -> list[dict[str, Any]]:
        rows = [
            r["payload"] for r in self.store.rows(
                "multimodal_events", {"event_type": "TEMPORAL_EVENT"}, limit=5000
            )
            if r["payload"].get("label") == label
        ]
        times = [self._iso(e.get("event_time", "")) for e in rows if e.get("event_time")]
        if len(set(times)) > 1:
            return [{"label": label, "conflict": "conflicting_event_times", "events": rows}]
        return []

    def statistics(self) -> dict[str, Any]:
        events = self.get_timeline()
        return {
            "timestamped_events": len(events),
            "with_capture_time": sum(1 for e in events if e.get("capture_time")),
            "with_transcription_time": sum(1 for e in events if e.get("transcription_time")),
        }
