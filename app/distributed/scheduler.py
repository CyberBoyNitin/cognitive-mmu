"""Resource-aware choice of local vs distributed retrieval source."""
from __future__ import annotations

from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore


class DistributedScheduler:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.history: list[dict[str, Any]] = []

    def decide(
        self,
        *,
        local_latency_ms: float,
        remote_latency_ms: float,
        remote_available: bool,
        bytes_required: int,
        task_id: str = "",
    ) -> dict[str, Any]:
        reasons = []
        source = "local"
        if not remote_available:
            reasons.append("remote_unavailable")
        elif remote_latency_ms + 50 < local_latency_ms:
            source = "remote"
            reasons.append("remote_latency_advantage")
        else:
            reasons.append("local_default")
        if bytes_required > self.settings.cpu_memory_budget_bytes:
            source = "fallback"
            reasons.append("resource_budget_exceeded")
        decision = {
            "source": source, "reasons": reasons, "task_id": task_id,
            "local_latency_ms": local_latency_ms,
            "remote_latency_ms": remote_latency_ms,
            "timestamp": utc_now(),
        }
        self.history.append(decision)
        return decision

    def statistics(self) -> dict[str, Any]:
        by_source: dict[str, int] = {}
        for decision in self.history:
            by_source[decision["source"]] = by_source.get(decision["source"], 0) + 1
        return {"decisions": len(self.history), "by_source": by_source}
