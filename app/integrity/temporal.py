"""Temporal validity policies with distinct memory lifetimes."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now

VALIDITY_POLICIES = {
    "stable_fact": 24 * 365,
    "user_preference": 90 * 24,
    "project_config": 30 * 24,
    "technical_doc": 14 * 24,
    "external_info": 24,
    "temporary_observation": 2,
}


def _parse(timestamp: str) -> float:
    try:
        parsed = datetime.fromisoformat(timestamp)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    except (ValueError, TypeError):
        return 0.0


class TemporalValidityEngine:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()

    def category(self, memory: dict[str, Any]) -> str:
        explicit = memory.get("temporal_validity", {}).get("category")
        if explicit in VALIDITY_POLICIES:
            return explicit
        metadata = memory.get("metadata", {}) or {}
        hint = str(metadata.get("category", "")).lower()
        for key in VALIDITY_POLICIES:
            if key in hint:
                return key
        return "project_config"

    def ttl_hours(self, memory: dict[str, Any]) -> float:
        override = memory.get("temporal_validity", {}).get("ttl_hours")
        return float(override or VALIDITY_POLICIES[self.category(memory)])

    def is_expired(self, memory: dict[str, Any], now: str | None = None) -> bool:
        reference = memory.get("last_verified_timestamp") or memory["creation_timestamp"]
        until = memory.get("temporal_validity", {}).get("valid_until")
        if until:
            return _parse(until) <= _parse(now or utc_now())
        return _parse(now or utc_now()) - _parse(reference) > self.ttl_hours(memory) * 3600

    def due_for_reverification(self, memory: dict[str, Any], now: str | None = None) -> bool:
        reference = memory.get("last_verified_timestamp") or memory["creation_timestamp"]
        elapsed_hours = (_parse(now or utc_now()) - _parse(reference)) / 3600
        return elapsed_hours >= self.settings.revalidation_interval_hours

    def classify(self, memory: dict[str, Any]) -> dict[str, Any]:
        return {
            "category": self.category(memory),
            "ttl_hours": self.ttl_hours(memory),
            "expired": self.is_expired(memory),
            "reverification_due": self.due_for_reverification(memory),
        }
