"""Structured KV-cache event emission with session/task context."""
from __future__ import annotations

from typing import Any, Callable

from ...memory.page import utc_now
from ...memory.page_store import PageStore

KNOWN_EVENTS = {
    "KV_CACHE_ALLOCATED", "KV_CACHE_REGISTERED", "KV_CACHE_HIT", "KV_CACHE_MISS",
    "KV_CACHE_VALIDATION_FAILED", "KV_CACHE_OFFLOAD_STARTED",
    "KV_CACHE_OFFLOAD_COMPLETED", "KV_CACHE_RESTORE_STARTED",
    "KV_CACHE_RESTORE_COMPLETED", "KV_CACHE_EVICTED", "KV_CACHE_EXPIRED",
    "KV_CACHE_INVALIDATED", "KV_TRANSFER_FAILED", "KV_PREFETCH_SCHEDULED",
    "KV_PREFETCH_USED", "KV_PREFETCH_WASTED", "KV_COMPATIBILITY_REJECTED",
    "KV_CACHE_STATE_TRANSITION", "KV_TRANSFER_DUPLICATE_SUPPRESSED",
}


class CacheEventEmitter:
    def __init__(
        self,
        store: PageStore,
        context_provider: Callable[[], dict[str, str]] | None = None,
    ) -> None:
        self.store = store
        self.context_provider = context_provider
        self.counts: dict[str, int] = {}

    def __call__(self, event_type: str, payload: dict[str, Any]) -> None:
        context = self.context_provider() if self.context_provider else {}
        enriched = {"session_id": "", "task_id": "", **context, **payload}
        self.store.add_kv_event(event_type, enriched, utc_now())
        self.counts[event_type] = self.counts.get(event_type, 0) + 1

    def list(self, event_type: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        return self.store.list_kv_events(event_type, limit)

    def statistics(self) -> dict[str, Any]:
        return {"by_type": dict(sorted(self.counts.items())), "known_types": sorted(KNOWN_EVENTS)}
