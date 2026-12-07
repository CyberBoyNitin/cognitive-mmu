"""Bounded, cancellable speculative paging worker."""
from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable

from ..core.config import Settings
from .page import utc_now
from .predictive_paging import Prediction, PredictivePagingEngine


@dataclass
class PrefetchRequest:
    page_id: str
    prediction: Prediction
    task_id: str
    session_id: str
    created_at: float = field(default_factory=time.time)
    status: str = "queued"

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "task_id": self.task_id,
            "session_id": self.session_id,
            "prediction_score": round(self.prediction.prediction_score, 6),
            "status": self.status,
            "queued_seconds": round(time.time() - self.created_at, 3),
        }


_MODES = {"disabled", "conservative", "aggressive"}


class Prefetcher:
    def __init__(
        self,
        manager: Any,
        settings: Settings | None = None,
        predictor: PredictivePagingEngine | None = None,
    ) -> None:
        self.manager = manager
        self.settings = settings or manager.settings
        self.predictor = predictor
        self.mode = self.settings.prefetch_mode
        # deque + per-run tasks avoids binding primitives to one event loop.
        self.queue: deque[PrefetchRequest] = deque(maxlen=self.settings.prefetch_queue_size)
        self._tasks: set[asyncio.Task] = set()
        self._task_by_page: dict[str, asyncio.Task] = {}
        self._cancelled_tasks: set[str] = set()
        self._pending: dict[str, PrefetchRequest] = {}
        self.stats: dict[str, int] = {
            "scheduled": 0, "started": 0, "completed": 0, "failed": 0,
            "cancelled": 0, "duplicates": 0, "used": 0, "promoted": 0,
        }
        self.history: list[dict[str, Any]] = []

    async def start(self) -> None:
        """No persistent worker: work is scheduled per inference boundary."""
        return None

    async def close(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        self._task_by_page.clear()
        self.queue.clear()

    def set_mode(self, mode: str) -> None:
        if mode not in _MODES:
            raise ValueError(f"Invalid prefetch mode: {mode}")
        self.mode = mode

    def predict_next_pages(
        self,
        task: Any,
        active_page_ids: Iterable[str],
        session_id: str = "",
        search_queries: list[str] | None = None,
    ) -> list[Prediction]:
        if self.mode == "disabled" or self.predictor is None:
            return []
        predictions = self.predictor.predict_next_pages(
            task, active_page_ids, session_id=session_id,
            search_queries=search_queries,
        )
        for prediction in predictions:
            self.manager._event("PAGE_PREDICTED", prediction.to_dict())
        return predictions

    async def schedule_prefetch(
        self,
        predictions: Iterable[Prediction],
        task_id: str,
        session_id: str,
    ) -> int:
        if self.mode == "disabled":
            return 0
        await self.start()
        limit = (
            self.settings.max_prefetch_pages
            if self.mode == "conservative"
            else self.settings.max_prefetch_pages * 2
        )
        scheduled = 0
        for prediction in predictions:
            if scheduled >= limit:
                break
            page_id = prediction.page_id
            if self.manager.is_page_resident(page_id) or page_id in self._pending:
                self.stats["duplicates"] += 1
                continue
            if prediction.prediction_score < self.settings.prediction_threshold:
                continue
            request = PrefetchRequest(page_id, prediction, task_id, session_id)
            self._pending[page_id] = request
            if len(self.queue) >= self.settings.prefetch_queue_size:
                self._pending.pop(page_id, None)
                break
            self.queue.append(request)
            task = asyncio.create_task(self.prefetch_page(request), name="cmmu-prefetch")
            self._tasks.add(task)
            self._task_by_page[page_id] = task
            task.add_done_callback(self._task_done)
            self.stats["scheduled"] += 1
            scheduled += 1
            self.manager._event(
                "PREFETCH_SCHEDULED",
                {"page_id": page_id, "task_id": task_id, "prediction_score": prediction.prediction_score},
            )
        return scheduled

    def _task_done(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        for page_id, pending_task in list(self._task_by_page.items()):
            if pending_task is task:
                self._task_by_page.pop(page_id, None)

    def cancel_prefetch(self, task_id: str | None = None, page_id: str | None = None) -> int:
        cancelled = 0
        for queued in list(self.queue):
            if (task_id and queued.task_id == task_id) or (page_id and queued.page_id == page_id):
                queued.status = "cancelled"
                self._cancelled_tasks.add(queued.task_id)
                self._pending.pop(queued.page_id, None)
                task = self._task_by_page.pop(queued.page_id, None)
                if task is not None:
                    task.cancel()
                cancelled += 1
        if task_id:
            self._cancelled_tasks.add(task_id)
        self.stats["cancelled"] += cancelled
        if cancelled:
            self.manager._event(
                "PREFETCH_CANCELLED",
                {"task_id": task_id, "page_id": page_id, "count": cancelled},
            )
        return cancelled

    def get_prefetch_queue(self) -> list[dict[str, Any]]:
        return [item.to_dict() for item in list(self.queue)]

    async def drain(self, timeout: float | None = None) -> int:
        """Wait for queued work at a safe inference boundary."""
        if not self._tasks:
            return len(self.queue)
        limit = timeout or self.settings.prefetch_timeout_seconds
        pending = list(self._tasks)
        try:
            await asyncio.wait_for(
                asyncio.gather(*pending, return_exceptions=True), timeout=limit
            )
        except asyncio.TimeoutError:
            self.manager._event("PREFETCH_TIMEOUT", {"pending": len(self._tasks)})
        return len(self._tasks)

    async def prefetch_page(self, request: PrefetchRequest) -> str:
        """Execute one bounded prefetch without mutating L1 directly."""
        request.status = "started"
        started = time.perf_counter()
        if request.task_id in self._cancelled_tasks:
            request.status = "cancelled"
            self._pending.pop(request.page_id, None)
            try:
                self.queue.remove(request)
            except ValueError:
                pass
            return "cancelled"
        self.stats["started"] += 1
        self.manager._event(
            "PREFETCH_STARTED",
            {"page_id": request.page_id, "task_id": request.task_id},
        )
        try:
            # Run on the orchestration loop: all L2/L1 mutation happens at a
            # generation boundary, so no lock is held across a thread switch.
            status = self.manager.prefetch_into_l2(
                request.page_id,
                {
                    "reason": "prefetch",
                    "prediction_id": request.prediction.prediction_id,
                    "session_id": request.session_id,
                    "task_id": request.task_id,
                    "prediction_score": request.prediction.prediction_score,
                },
            )
        except Exception as exc:
            status = "failed"
            self.manager._event(
                "PREFETCH_FAILED",
                {
                    "page_id": request.page_id,
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
        latency = (time.perf_counter() - started) * 1000.0
        request.status = status
        self._pending.pop(request.page_id, None)
        try:
            self.queue.remove(request)
        except ValueError:
            pass
        if status in {"loaded_l2", "already_present"}:
            self.stats["completed"] += 1
            self.manager.learning.record_prefetch_outcome(
                request.page_id, request.session_id, request.task_id,
                "completed", used=False, latency_ms=latency,
            )
            if self._should_promote(request):
                if self.manager.promote_prefetched(
                    request.page_id,
                    task_id=request.task_id,
                    session_id=request.session_id,
                    prediction_id=request.prediction.prediction_id,
                ):
                    self.stats["promoted"] += 1
        elif status == "duplicate":
            self.stats["duplicates"] += 1
        else:
            self.stats["failed"] += 1
        self.history.append(
            {
                "page_id": request.page_id,
                "status": status,
                "latency_ms": round(latency, 3),
                "timestamp": utc_now(),
            }
        )
        self.manager._event(
            "PREFETCH_COMPLETED",
            {
                "page_id": request.page_id, "status": status,
                "latency_ms": round(latency, 3),
            },
        )
        return status

    def _should_promote(self, request: PrefetchRequest) -> bool:
        if self.mode == "disabled":
            return False
        score = request.prediction.prediction_score
        if self.mode == "conservative":
            return score >= self.settings.prediction_threshold + 0.20
        return score >= self.settings.prediction_threshold

    def mark_used(
        self, page_id: str, task_id: str, session_id: str, latency_ms: float = 0.0
    ) -> None:
        self.stats["used"] += 1
        self.manager.learning.record_prefetch_outcome(
            page_id, session_id, task_id, "used", used=True, latency_ms=latency_ms
        )
        self.manager._event("PREFETCH_USED", {"page_id": page_id, "task_id": task_id})
        self.manager._update_prediction_outcome(page_id, task_id, "used")

    def mark_wasted(self, page_id: str, reason: str) -> None:
        self.manager._event(
            "PREFETCH_WASTED", {"page_id": page_id, "reason": reason}
        )
        self.manager._update_prediction_outcome(page_id, "", "wasted")

    def get_prefetch_statistics(self) -> dict[str, Any]:
        completed = max(0, self.stats["completed"])
        return {
            **self.stats,
            "mode": self.mode,
            "queue_size": len(self.queue),
            "pending_pages": sorted(self._pending),
            "useful_prefetch_precision": (
                self.stats["used"] / completed if completed else 0.0
            ),
            "recent": self.history[-10:],
        }

