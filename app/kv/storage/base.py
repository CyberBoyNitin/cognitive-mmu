"""Storage interface for execution-memory tiers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..cache_manifest import CacheManifest
from ..cache_types import StorageTier


class KVStorageBackend(ABC):
    tier: StorageTier

    @abstractmethod
    def put(self, address: str, payload: bytes, manifest: CacheManifest) -> None:
        raise NotImplementedError

    @abstractmethod
    def get(self, address: str) -> bytes:
        raise NotImplementedError

    @abstractmethod
    def delete(self, address: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def size_bytes(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def count(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def list_addresses(self) -> list[str]:
        raise NotImplementedError

    def health(self) -> dict[str, Any]:
        return {
            "tier": self.tier.value,
            "size_bytes": self.size_bytes(),
            "count": self.count(),
            "healthy": True,
        }
