"""CPU-only mock adapter: real state machine, simulated computation.

It never claims GPU timing. Prefill work is actual local hashing/byte work;
recorded latencies are real wall-clock measurements of that simulated work.
"""
from __future__ import annotations

import hashlib
import time
from typing import Any

from ...core.config import Settings
from ..cache_integrity import CacheIntegrity
from ..cache_manifest import CacheManifest
from ..cache_types import CacheCapabilities, CompatibilityResult, CompatibilityVerdict
from ..compatibility_validator import CompatibilityValidator
from .base import KVCacheAdapter


class MockKVCacheAdapter(KVCacheAdapter):
    name = "mock"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.validator = CompatibilityValidator(self.settings)
        self.integrity = CacheIntegrity(self.settings.kv_integrity_checks)
        self._objects: dict[str, bytes] = {}
        self.stats: dict[str, int] = {"prefill": 0, "hits": 0, "misses": 0, "released": 0}

    def get_capabilities(self) -> CacheCapabilities:
        return CacheCapabilities(
            runtime="mock",
            runtime_version="0.3",
            gpu_cache_access=False,
            cpu_offloading=True,
            nvme_offloading=self.settings.kv_nvme_offload_enabled,
            prefix_reuse=True,
            arbitrary_block_relocation=False,
            attention_inspection=False,
            cache_export="limited",
            cache_import="limited",
            in_process_reuse=True,
            notes=[
                "Simulated GPU tier: byte accounting is real, hardware timing is not.",
                "Cache payloads are deterministic test bytes, not transformer tensors.",
            ],
        )

    def get_runtime_metadata(self) -> dict[str, Any]:
        return {
            "runtime": "mock",
            "version": "0.3",
            "device": "cpu",
            "gpu_available": False,
            "manifest_source": "operator_configuration",
        }

    def prefill(
        self,
        token_ids: list[int],
        manifest: CacheManifest,
        cache_key: str,
        position_ids: list[int] | None = None,
        cached_state: Any = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        if cached_state is not None:
            self._objects[cache_key] = bytes(cached_state)
            return {
                "status": "reused_in_process",
                "prefill_tokens": 0,
                "cache_key": cache_key,
                "latency_ms": (time.perf_counter() - started) * 1000.0,
            }
        digest = hashlib.sha256(
            (cache_key + ",".join(map(str, token_ids))).encode("utf-8")
        ).digest()
        payload = digest * max(1, min(64, len(token_ids)))
        self._objects[cache_key] = payload
        self.stats["prefill"] += 1
        return {
            "status": "prefilled",
            "prefill_tokens": len(token_ids),
            "cache_key": cache_key,
            "byte_size": len(payload),
            "checksum": self.integrity.checksum(payload),
            "latency_ms": (time.perf_counter() - started) * 1000.0,
        }

    def lookup_prefix(self, cache_key: str) -> bytes | None:
        payload = self._objects.get(cache_key)
        if payload is None:
            self.stats["misses"] += 1
        else:
            self.stats["hits"] += 1
        return payload

    def restore_cache(self, cache_key: str) -> bytes | None:
        return self._objects.get(cache_key)

    def offload_cache(self, cache_key: str, tier: str) -> bool:
        if tier not in {"L2_CPU", "L3_NVME"}:
            return False
        return self._objects.pop(cache_key, None) is not None

    def release_cache(self, cache_key: str) -> bool:
        removed = self._objects.pop(cache_key, None) is not None
        self.stats["released"] += int(removed)
        return removed

    def get_cache_stats(self) -> dict[str, Any]:
        return {
            **self.stats,
            "in_process_objects": len(self._objects),
            "bytes": sum(len(v) for v in self._objects.values()),
        }

    def validate_cache(self, cache_key: str, manifest: CacheManifest) -> CompatibilityVerdict:
        return CompatibilityVerdict(CompatibilityResult.EXACT_MATCH, ["mock adapter accepts verified manifests"])

    def synchronize(self) -> None:
        return None

    def shutdown(self) -> None:
        self._objects.clear()
