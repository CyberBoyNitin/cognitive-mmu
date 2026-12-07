"""Hierarchical KV-cache transfer engine with verified state transitions."""
from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

from ..core.config import Settings
from ..core.exceptions import CacheStateError, TransferError
from ..memory.page import utc_now
from .cache_integrity import CacheIntegrity
from .cache_registry import CacheRegistry
from .cache_types import CacheState, StorageTier, TransferRecord
from .scheduling.concurrency import TransferCoordinator
from .storage.base import KVStorageBackend

EventFn = Callable[[str, dict[str, Any]], None]


class CacheTransferEngine:
    def __init__(
        self,
        storages: dict[StorageTier, KVStorageBackend],
        registry: CacheRegistry,
        lifecycle: Any,
        integrity: CacheIntegrity,
        settings: Settings | None = None,
        event_fn: EventFn | None = None,
        coordinator: TransferCoordinator | None = None,
    ) -> None:
        self.storages = storages
        self.registry = registry
        self.lifecycle = lifecycle
        self.integrity = integrity
        self.settings = settings or Settings()
        self.event_fn = event_fn
        self.coordinator = coordinator or TransferCoordinator(self.settings)
        self._records: dict[str, TransferRecord] = {}

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.event_fn:
            self.event_fn(event_type, payload)

    def _storage(self, tier: StorageTier) -> KVStorageBackend:
        backend = self.storages.get(tier)
        if backend is None:
            raise TransferError(f"No storage backend registered for {tier.value}")
        return backend

    def _do_transfer(
        self, address: str, source: StorageTier, destination: StorageTier, transfer_id: str
    ) -> TransferRecord:
        started = time.perf_counter()
        record = TransferRecord(
            transfer_id=transfer_id,
            cache_address=address,
            source_tier=source.value,
            dest_tier=destination.value,
            status="running",
            created_at=utc_now(),
        )
        self._records[transfer_id] = record
        handle = self.registry.get_handle(address)
        manifest = self.registry.get_manifest(address)
        if handle is None or manifest is None:
            record.status = "failed"
            record.error = "unknown cache address or missing manifest"
            self._finish(record, None)
            return record
        previous_state = handle.state
        try:
            if self.coordinator.is_cancelled(transfer_id):
                raise TransferError("transfer cancelled before start")
            if destination == StorageTier.CPU:
                self.lifecycle.begin_offload(address)
            elif destination == StorageTier.NVME:
                self.lifecycle.begin_offload(address)
            else:
                self.lifecycle.begin_restore(address)
            self._emit(
                "KV_CACHE_OFFLOAD_STARTED" if destination != StorageTier.GPU
                else "KV_CACHE_RESTORE_STARTED",
                {
                    "cache_address": address,
                    "source_tier": source.value,
                    "dest_tier": destination.value,
                },
            )
            payload = self._storage(source).get(address)
            if self.settings.kv_integrity_checks and handle.integrity_checksum:
                if self.integrity.checksum(payload) != handle.integrity_checksum:
                    raise TransferError("payload checksum mismatch before transfer")
            self._storage(destination).put(address, payload, manifest)
            handle.tier = destination
            handle.last_accessed = utc_now()
            handle.version += 1
            if destination == StorageTier.GPU:
                self.lifecycle.complete_restore(address, destination)
            else:
                self.lifecycle.complete_offload(address, destination)
            handle.state = self.lifecycle.get_state(address) or handle.state
            self.registry.update_handle(handle, manifest)
            record.status = "completed"
            record.byte_count = len(payload)
            self._emit(
                "KV_CACHE_OFFLOAD_COMPLETED" if destination != StorageTier.GPU
                else "KV_CACHE_RESTORE_COMPLETED",
                {
                    "cache_address": address,
                    "source_tier": source.value,
                    "dest_tier": destination.value,
                    "byte_count": len(payload),
                },
            )
        except Exception as exc:
            record.status = "failed"
            record.error = f"{type(exc).__name__}: {exc}"
            try:
                if self.lifecycle.get_state(address) in {
                    CacheState.OFFLOADING, CacheState.RESTORING
                }:
                    self.lifecycle.transition_state(
                        address, CacheState.ERROR, "transfer_failed"
                    )
            except CacheStateError:
                pass
            handle.state = self.lifecycle.get_state(address) or CacheState.ERROR
            self.registry.update_handle(handle, manifest)
            self._emit(
                "KV_TRANSFER_FAILED",
                {
                    "cache_address": address,
                    "source_tier": source.value,
                    "dest_tier": destination.value,
                    "error": record.error,
                },
            )
        finally:
            record.duration_ms = (time.perf_counter() - started) * 1000.0
            self._finish(record, destination)
        return record

    def _finish(self, record: TransferRecord, destination: StorageTier | None) -> None:
        self._records[record.transfer_id] = record
        self.store_transfer(record)
        key = (record.cache_address, record.dest_tier)
        self.coordinator.finish(record.transfer_id, key)

    def store_transfer(self, record: TransferRecord) -> None:
        self.registry.store.add_kv_transfer(record.to_dict())

    async def _schedule(
        self, address: str, source: StorageTier, destination: StorageTier
    ) -> TransferRecord:
        key = (address, destination.value)
        transfer_id, future, duplicate = self.coordinator.submit(
            self._do_transfer, address, source, destination,
            key=key, pass_transfer_id=True,
        )
        if duplicate:
            self._emit(
                "KV_TRANSFER_DUPLICATE_SUPPRESSED",
                {"cache_address": address, "transfer_id": transfer_id},
            )
        return await asyncio.wrap_future(future)

    async def offload_to_cpu(self, address: str) -> TransferRecord:
        return await self._schedule(address, StorageTier.GPU, StorageTier.CPU)

    async def offload_to_nvme(self, address: str) -> TransferRecord:
        return await self._schedule(address, StorageTier.CPU, StorageTier.NVME)

    async def restore_to_cpu(self, address: str) -> TransferRecord:
        return await self._schedule(address, StorageTier.NVME, StorageTier.CPU)

    async def restore_to_gpu(self, address: str) -> TransferRecord:
        return await self._schedule(address, StorageTier.CPU, StorageTier.GPU)

    def cancel_transfer(self, transfer_id: str) -> bool:
        cancelled = self.coordinator.cancel(transfer_id)
        if cancelled:
            record = self._records.get(transfer_id)
            if record:
                record.status = "cancelled"
                self.store_transfer(record)
        return cancelled

    def get_transfer_status(self, transfer_id: str) -> dict[str, Any] | None:
        record = self._records.get(transfer_id)
        return record.to_dict() if record else None

    def list_transfers(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.registry.store.list_kv_transfers(limit)

    def statistics(self) -> dict[str, Any]:
        rows = self.list_transfers(limit=1000)
        completed = [r for r in rows if r["status"] == "completed"]
        by_direction: dict[str, dict[str, float]] = {}
        for record in completed:
            key = f"{record['source_tier']}->{record['dest_tier']}"
            bucket = by_direction.setdefault(
                key, {"count": 0, "bytes": 0, "total_ms": 0.0}
            )
            bucket["count"] += 1
            bucket["bytes"] += record["byte_count"]
            bucket["total_ms"] += record["duration_ms"]
        return {
            "total": len(rows),
            "completed": len(completed),
            "failed": sum(1 for r in rows if r["status"] == "failed"),
            "in_flight": len(self.coordinator.get_inflight()),
            "by_direction": by_direction,
        }
