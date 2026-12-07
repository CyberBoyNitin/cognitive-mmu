"""Bounded async scheduling facade over the transfer engine."""
from __future__ import annotations

import asyncio
from typing import Any

from ...core.config import Settings
from ..cache_transfer import CacheTransferEngine
from ..cache_types import StorageTier, TransferRecord


class TransferScheduler:
    def __init__(
        self, engine: CacheTransferEngine, settings: Settings | None = None
    ) -> None:
        self.engine = engine
        self.settings = settings or Settings()
        self._semaphore = asyncio.Semaphore(self.settings.kv_max_concurrent_transfers)

    async def schedule(self, address: str, destination: StorageTier) -> TransferRecord:
        async with self._semaphore:
            if destination == StorageTier.CPU:
                return await self.engine.offload_to_cpu(address)
            if destination == StorageTier.NVME:
                return await self.engine.offload_to_nvme(address)
            return await self.engine.restore_to_gpu(address)

    async def drain(self) -> dict[str, Any]:
        inflight = self.engine.coordinator.get_inflight()
        if inflight:
            await asyncio.sleep(0)  # cooperative boundary; futures are awaited by callers
        return {"in_flight": inflight}

    def cancel(self, transfer_id: str) -> bool:
        return self.engine.cancel_transfer(transfer_id)
