"""Bounded, resource-aware memory scheduler."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore


@dataclass
class ResourceRequest:
    task_id: str
    bytes_required: int
    context_tokens: int = 0
    deadline_ms: float = 0.0
    concurrent_sessions: int = 1
    prefetch_requested: bool = False
    consolidation_requested: bool = False


class ResourceAwareScheduler:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.allocated_bytes = 0
        self.sessions: set[str] = set()
        self.history: list[dict[str, Any]] = []

    def plan(self, request: ResourceRequest) -> dict[str, Any]:
        if not self.settings.scheduler_enabled:
            return {"enabled": False, "admit": True, "reason": "scheduler disabled"}
        reasons = []
        admit = True
        if len(self.sessions) + request.concurrent_sessions > self.settings.max_concurrent_sessions:
            admit = False
            reasons.append("concurrency_limit")
        if self.allocated_bytes + request.bytes_required > self.settings.cpu_memory_budget_bytes:
            admit = False
            reasons.append("cpu_memory_budget")
        if request.context_tokens > self.settings.max_l1_tokens:
            admit = False
            reasons.append("context_budget")
        prefetch_budget = 0
        if admit and request.prefetch_requested:
            prefetch_budget = min(
                self.settings.max_prefetch_pages,
                max(0, self.settings.max_l1_tokens - request.context_tokens) // max(1, self.settings.page_size),
            )
            if prefetch_budget == 0:
                reasons.append("no_prefetch_capacity")
        retrieve_depth = 8 if request.deadline_ms <= 0 else max(2, min(8, int(request.deadline_ms / 100)))
        decision = {
            "enabled": True,
            "admit": admit,
            "reasons": reasons or ["within_budget"],
            "placement": "L1" if request.context_tokens else "L2",
            "retrieval_depth": retrieve_depth,
            "prefetch_budget": prefetch_budget,
            "allow_consolidation": admit and request.consolidation_requested,
            "timestamp": utc_now(),
            "task_id": request.task_id,
        }
        if admit:
            self.allocated_bytes += request.bytes_required
            self.sessions.add(request.task_id)
        self.history.append(decision)
        return decision

    def release(self, task_id: str, bytes_released: int) -> None:
        self.allocated_bytes = max(0, self.allocated_bytes - bytes_released)
        self.sessions.discard(task_id)

    def statistics(self) -> dict[str, Any]:
        return {
            "enabled": self.settings.scheduler_enabled,
            "allocated_bytes": self.allocated_bytes,
            "cpu_budget_bytes": self.settings.cpu_memory_budget_bytes,
            "storage_budget_bytes": self.settings.storage_budget_bytes,
            "active_tasks": len(self.sessions),
            "max_concurrent_sessions": self.settings.max_concurrent_sessions,
            "decisions": len(self.history),
        }
