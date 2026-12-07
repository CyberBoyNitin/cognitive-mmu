"""Bounded transfer coordination with duplicate suppression and cancellation."""
from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable

from ...core.config import Settings


class TransferCoordinator:
    """Owns all transfer workers and in-flight operation bookkeeping."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self._pool = ThreadPoolExecutor(
            max_workers=self.settings.kv_max_concurrent_transfers,
            thread_name_prefix="cmmu-kv-transfer",
        )
        self._lock = threading.RLock()
        self._inflight: dict[str, Future] = {}
        self._by_key: dict[tuple[str, ...], str] = {}
        self._counter = 0
        self._cancelled: set[str] = set()

    def submit(
        self,
        fn: Callable[..., Any],
        *args: Any,
        key: tuple[str, ...] | None = None,
        pass_transfer_id: bool = False,
    ) -> tuple[str, Future, bool]:
        """Return (transfer_id, future, was_deduplicated)."""
        with self._lock:
            if key is not None and key in self._by_key:
                existing = self._by_key[key]
                return existing, self._inflight[existing], True
            self._counter += 1
            transfer_id = f"TRF_{self._counter:06d}_{id(fn) % 100000:05d}"
            call_args = (*args, transfer_id) if pass_transfer_id else args
            future = self._pool.submit(fn, *call_args)
            self._inflight[transfer_id] = future
            if key is not None:
                self._by_key[key] = transfer_id
            return transfer_id, future, False

    def finish(self, transfer_id: str, key: tuple[str, ...] | None = None) -> None:
        with self._lock:
            self._inflight.pop(transfer_id, None)
            if key is not None and self._by_key.get(key) == transfer_id:
                self._by_key.pop(key, None)
            self._cancelled.discard(transfer_id)

    def cancel(self, transfer_id: str) -> bool:
        with self._lock:
            future = self._inflight.get(transfer_id)
            if future is None:
                return False
            self._cancelled.add(transfer_id)
            return future.cancel()

    def cancel_key(self, key: tuple[str, ...]) -> bool:
        with self._lock:
            transfer_id = self._by_key.get(key)
        return self.cancel(transfer_id) if transfer_id else False

    def is_cancelled(self, transfer_id: str) -> bool:
        with self._lock:
            return transfer_id in self._cancelled

    def get_inflight(self) -> dict[str, str]:
        with self._lock:
            return {tid: "running" for tid in self._inflight}

    def shutdown(self, wait: bool = False) -> None:
        self._pool.shutdown(wait=wait, cancel_futures=True)
