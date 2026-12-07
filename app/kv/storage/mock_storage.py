"""CPU-only implementation of the three execution-memory tiers.

GPU tier is an in-memory *simulation*: byte accounting is real, hardware
latency is not measured. NVMe tier is real file-backed storage with atomic
writes and manifest+checksum inside each cache file.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from ...core.exceptions import CacheCapacityError, CacheIntegrityError
from ..cache_integrity import CacheIntegrity
from ..cache_manifest import CacheManifest
from ..cache_types import StorageTier
from .base import KVStorageBackend


class InMemoryStorage(KVStorageBackend):
    """Bounded in-memory tier used as mock GPU and mock CPU storage."""

    def __init__(self, tier: StorageTier, capacity_bytes: int) -> None:
        self.tier = tier
        self.capacity_bytes = capacity_bytes
        self._lock = threading.RLock()
        self._objects: dict[str, bytes] = {}

    def put(self, address: str, payload: bytes, manifest: CacheManifest) -> None:
        with self._lock:
            current = len(self._objects.get(address, b""))
            projected = self.size_bytes() - current + len(payload)
            if projected > self.capacity_bytes:
                raise CacheCapacityError(
                    f"{self.tier.value} capacity {self.capacity_bytes} bytes exceeded "
                    f"by {projected - self.capacity_bytes} bytes"
                )
            self._objects[address] = payload

    def get(self, address: str) -> bytes:
        with self._lock:
            if address not in self._objects:
                raise KeyError(address)
            return bytes(self._objects[address])

    def delete(self, address: str) -> bool:
        with self._lock:
            return self._objects.pop(address, None) is not None

    def size_bytes(self) -> int:
        with self._lock:
            return sum(len(v) for v in self._objects.values())

    def count(self) -> int:
        with self._lock:
            return len(self._objects)

    def list_addresses(self) -> list[str]:
        with self._lock:
            return sorted(self._objects)

    def health(self) -> dict[str, Any]:
        return {
            **super().health(),
            "capacity_bytes": self.capacity_bytes,
            "simulated": self.tier == StorageTier.GPU,
        }


class MockGPUStorage(InMemoryStorage):
    def __init__(self, capacity_bytes: int) -> None:
        super().__init__(StorageTier.GPU, capacity_bytes)

    def health(self) -> dict[str, Any]:
        return {
            **super().health(),
            "note": "Simulated GPU tier; byte accounting is real, hardware timing is not.",
        }


class MockCPUStorage(InMemoryStorage):
    def __init__(self, capacity_bytes: int) -> None:
        super().__init__(StorageTier.CPU, capacity_bytes)


class NVMeStorage(KVStorageBackend):
    """Real file-backed NVMe simulation (local filesystem, atomic writes)."""

    tier = StorageTier.NVME

    def __init__(
        self,
        root: Path | str,
        capacity_bytes: int,
        integrity: CacheIntegrity | None = None,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.capacity_bytes = capacity_bytes
        self.integrity = integrity or CacheIntegrity()
        self._lock = threading.RLock()

    def _path(self, address: str) -> Path:
        return self.root / f"{address}.kvcache"

    def put(self, address: str, payload: bytes, manifest: CacheManifest) -> None:
        envelope = self.integrity.wrap(manifest, payload)
        with self._lock:
            current = len(self._path(address).read_bytes()) if self._path(address).exists() else 0
            projected = self.size_bytes() - current + len(envelope)
            if projected > self.capacity_bytes:
                raise CacheCapacityError(
                    f"NVMe quota {self.capacity_bytes} bytes exceeded ({projected} projected)"
                )
        self.integrity.write_atomic(self._path(address), envelope)

    def get(self, address: str) -> bytes:
        path = self._path(address)
        if not path.exists():
            raise KeyError(address)
        manifest, payload = self.integrity.unwrap(self.integrity.read_file(path))
        return payload

    def get_manifest(self, address: str) -> CacheManifest:
        path = self._path(address)
        if not path.exists():
            raise KeyError(address)
        manifest, _ = self.integrity.unwrap(self.integrity.read_file(path))
        return manifest

    def delete(self, address: str) -> bool:
        path = self._path(address)
        if not path.exists():
            return False
        path.unlink()
        return True

    def size_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.root.glob("*.kvcache"))

    def count(self) -> int:
        return len(list(self.root.glob("*.kvcache")))

    def list_addresses(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.kvcache"))

    def recover(self) -> dict[str, int]:
        """Scan files, drop partial/corrupt objects, return recovery counts."""
        valid = 0
        invalid = 0
        for path in list(self.root.glob("*.kvcache")) + list(self.root.glob(".cmmu_kv_*")):
            if path.name.startswith(".cmmu_kv_"):
                path.unlink()
                invalid += 1
                continue
            try:
                self.integrity.unwrap(path.read_bytes())
                valid += 1
            except CacheIntegrityError:
                path.unlink()
                invalid += 1
        return {"valid": valid, "invalid_removed": invalid}

    def health(self) -> dict[str, Any]:
        return {
            **super().health(),
            "capacity_bytes": self.capacity_bytes,
            "path": str(self.root),
        }
