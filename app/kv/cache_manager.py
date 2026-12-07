"""Central controller for Cognitive MMU execution memory (v0.3)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from ..core.config import Settings
from ..core.exceptions import CacheCapacityError, CacheStateError
from ..inference.runtime_selector import RuntimeSelection, select_runtime
from ..memory.page_store import PageStore
from .cache_handle import KVCacheAddress, KVCacheHandle
from .cache_integrity import CacheIntegrity
from .cache_lifecycle import CacheLifecycle
from .cache_manifest import CacheManifest
from .cache_registry import CacheRegistry
from .cache_transfer import CacheTransferEngine
from .cache_types import (
    CacheState, CompatibilityResult, CompatibilityVerdict, StorageTier, TransferRecord,
)
from .compatibility_validator import CompatibilityValidator
from .observability.cache_events import CacheEventEmitter
from .observability.cache_metrics import CacheMetrics
from .observability.diagnostics import format_execution_memory
from .scheduling.cache_admission import KVAdmissionDecision, CacheAdmissionController
from .scheduling.concurrency import TransferCoordinator
from .scheduling.residency_policy import CacheResidencyPolicy
from .scheduling.transfer_scheduler import TransferScheduler
from .storage.base import KVStorageBackend
from .storage.mock_storage import MockCPUStorage, MockGPUStorage, NVMeStorage


@dataclass
class CacheLookupResult:
    found: bool
    cache_address: str = ""
    verdict: CompatibilityVerdict | None = None
    reason: str = ""
    handle: KVCacheHandle | None = None
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "found": self.found,
            "cache_address": self.cache_address,
            "verdict": self.verdict.to_dict() if self.verdict else None,
            "reason": self.reason,
            "latency_ms": round(self.latency_ms, 3),
        }


class KVCacheManager:
    """Owns virtual cache addresses, tiers, lifecycle and transfer policy."""

    def __init__(self, store: PageStore, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.store = store
        self.session_id = ""
        self.task_id = ""
        self.emitter = CacheEventEmitter(
            store, lambda: {"session_id": self.session_id, "task_id": self.task_id}
        )
        self.registry = CacheRegistry(store, self.emitter)
        self.lifecycle = CacheLifecycle(self.emitter)
        self.integrity = CacheIntegrity(self.settings.kv_integrity_checks)
        self.validator = CompatibilityValidator(self.settings)
        self.selection: RuntimeSelection = select_runtime(self.settings)
        self.adapter = self.selection.adapter

        # The GPU tier is explicitly simulated on CPU-only machines. Capacity
        # is either operator-supplied or a clearly labelled mock default.
        self.gpu_capacity_is_simulated = self.settings.kv_gpu_cache_bytes is None
        gpu_capacity = self.settings.kv_gpu_cache_bytes or (64 * 1024 * 1024)
        self.storages: dict[StorageTier, KVStorageBackend] = {
            StorageTier.GPU: MockGPUStorage(gpu_capacity),
            StorageTier.CPU: MockCPUStorage(self.settings.kv_cpu_cache_bytes),
            StorageTier.NVME: NVMeStorage(
                self.settings.kv_nvme_path, self.settings.kv_nvme_cache_bytes, self.integrity
            ),
        }
        self.coordinator = TransferCoordinator(self.settings)
        self.transfer = CacheTransferEngine(
            storages=self.storages, registry=self.registry, lifecycle=self.lifecycle,
            integrity=self.integrity, settings=self.settings, event_fn=self.emitter,
            coordinator=self.coordinator,
        )
        self.scheduler = TransferScheduler(self.transfer, self.settings)
        self.residency = CacheResidencyPolicy(self.settings)
        self.admission = CacheAdmissionController(self.settings)
        self.metrics = CacheMetrics(
            self.emitter, self.transfer, self.storages, self.adapter, self.lifecycle
        )
        self.recovery_report = self.storages[StorageTier.NVME].recover()
        self.stats: dict[str, int] = {"hits": 0, "misses": 0, "registrations": 0}

    # -- basics ------------------------------------------------------------
    def begin_task(self, session_id: str, task_id: str) -> None:
        self.session_id = session_id
        self.task_id = task_id

    def capabilities(self) -> dict[str, Any]:
        data = self.selection.to_dict()
        data["runtime_ownership"] = (
            "Runtime owns its physical allocator; Cognitive MMU only uses "
            "documented interfaces and its own logical tiers."
        )
        data["recovery"] = self.recovery_report
        return data

    def allocate_cache_address(self) -> KVCacheAddress:
        address = self.registry.allocate_cache_address()
        self.emitter("KV_CACHE_ALLOCATED", {"cache_address": str(address)})
        return address

    def register_cache_object(
        self,
        manifest: CacheManifest,
        cache_key: str,
        byte_size: int,
        token_ids: list[int],
        semantic_page_ids: list[str] | None = None,
        tier: StorageTier = StorageTier.GPU,
    ) -> KVCacheHandle:
        address = self.allocate_cache_address()
        handle = KVCacheHandle(
            cache_address=address,
            object_id=self.registry.next_object_id(),
            cache_key=cache_key,
            token_fingerprint=manifest.token_fingerprint,
            prefix_fingerprint=manifest.prefix_fingerprint,
            model_fingerprint=manifest.weight_fingerprint,
            position_start=manifest.position_start,
            position_end=manifest.position_end,
            tier=tier,
            state=CacheState.ACTIVE,
            semantic_page_ids=list(semantic_page_ids or []),
            session_id=manifest.session_id or self.session_id,
            tenant_id=manifest.tenant_id,
            byte_size=byte_size,
            integrity_checksum=self.integrity.checksum(
                ("|".join(map(str, token_ids))).encode("utf-8")
            ),
            version=manifest.cache_format_version,
        )
        self.registry.register_cache_object(handle, manifest, semantic_page_ids)
        self.lifecycle.initialize(str(address), CacheState.ACTIVE)
        self.stats["registrations"] += 1
        return handle

    # -- lookup / validation ----------------------------------------------
    def lookup(
        self,
        cache_key: str,
        active_manifest: CacheManifest,
        session_id: str | None = None,
    ) -> CacheLookupResult:
        started = time.perf_counter()
        for handle in self.registry.find_by_key(cache_key):
            valid, reason = self.registry.validate_cache_reference(str(handle.cache_address))
            if not valid:
                self.emitter(
                    "KV_CACHE_VALIDATION_FAILED",
                    {"cache_address": str(handle.cache_address), "reason": reason},
                )
                continue
            cached_manifest = self.registry.get_manifest(str(handle.cache_address))
            if cached_manifest is None:
                continue
            verdict = self.validator.validate(
                cached_manifest, active_manifest,
                namespace=active_manifest.namespace,
            )
            if not verdict.reusable:
                self.emitter(
                    "KV_COMPATIBILITY_REJECTED",
                    {
                        "cache_address": str(handle.cache_address),
                        "result": verdict.result.value,
                        "reasons": verdict.reasons,
                    },
                )
                return CacheLookupResult(
                    False, str(handle.cache_address), verdict,
                    "; ".join(verdict.reasons),
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                )
            self.emitter(
                "KV_CACHE_HIT",
                {
                    "cache_address": str(handle.cache_address),
                    "tier": handle.tier.value,
                    "byte_count": handle.byte_size,
                },
            )
            self.stats["hits"] += 1
            handle.last_accessed = time.strftime("%Y-%m-%dT%H:%M:%S")
            self.registry.update_handle(handle)
            return CacheLookupResult(
                True, str(handle.cache_address), verdict, "compatible cache found",
                handle, (time.perf_counter() - started) * 1000.0,
            )
        self.emitter("KV_CACHE_MISS", {"cache_key": cache_key})
        self.stats["misses"] += 1
        return CacheLookupResult(
            False, "", None, "no compatible cache",
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )

    def validate_reference(
        self, address: str, active_manifest: CacheManifest | None = None
    ) -> dict[str, Any]:
        valid, reason = self.registry.validate_cache_reference(address)
        verdict = None
        if valid and active_manifest is not None:
            manifest = self.registry.get_manifest(address)
            if manifest:
                verdict = self.validator.validate(
                    manifest, active_manifest, namespace=active_manifest.namespace
                )
                valid = verdict.reusable
                reason = "; ".join(verdict.reasons)
        return {
            "cache_address": address,
            "valid": valid,
            "reason": reason,
            "verdict": verdict.to_dict() if verdict else None,
        }

    # -- transfers ---------------------------------------------------------
    async def offload(self, address: str, tier: str) -> dict[str, Any]:
        target = StorageTier(tier)
        handle = self.registry.get_handle(address)
        if handle is None:
            return {"status": "failed", "error": "unknown cache address"}
        if not self.settings.kv_cpu_offload_enabled and target == StorageTier.CPU:
            return {"status": "unsupported", "error": "CPU offloading disabled"}
        if not self.settings.kv_nvme_offload_enabled and target == StorageTier.NVME:
            return {"status": "unsupported", "error": "NVMe offloading disabled"}
        if self.lifecycle.is_protected(address):
            return {"status": "rejected", "error": "cache is pinned or referenced"}

        # Prefer a documented runtime-native CPU offload path when available.
        caps = self.adapter.get_capabilities()
        if target == StorageTier.CPU and caps.cpu_offloading and self.selection.selected != "mock":
            started = time.perf_counter()
            try:
                ok = self.adapter.offload_cache(handle.cache_key, target.value)
            except Exception as exc:
                ok = False
                error = str(exc)
            else:
                error = ""
            duration = (time.perf_counter() - started) * 1000.0
            if not ok:
                return {"status": "failed", "error": error or "runtime offload refused"}
            self.lifecycle.begin_offload(address)
            self.lifecycle.complete_offload(address, target)
            handle.tier = target
            handle.state = self.lifecycle.get_state(address) or handle.state
            self.registry.update_handle(handle)
            native_record = TransferRecord(
                transfer_id=f"TRF_NATIVE_{int(started * 1000)}",
                cache_address=address,
                source_tier=StorageTier.GPU.value,
                dest_tier=target.value,
                status="completed",
                byte_count=handle.byte_size,
                duration_ms=duration,
                created_at=utc_now(),
                metadata={"path": "runtime_native", "runtime": self.selection.selected},
            )
            self.transfer.store_transfer(native_record)
            self.emitter(
                "KV_CACHE_OFFLOAD_COMPLETED",
                {
                    "cache_address": address, "source_tier": StorageTier.GPU.value,
                    "dest_tier": target.value, "byte_count": handle.byte_size,
                    "path": "runtime_native",
                },
            )
            return native_record.to_dict()

        if target == StorageTier.NVME:
            record = await self.transfer.offload_to_nvme(address)
        else:
            record = await self.transfer.offload_to_cpu(address)
        return record.to_dict()

    async def restore(self, address: str, tier: str) -> dict[str, Any]:
        target = StorageTier(tier)
        handle = self.registry.get_handle(address)
        caps = self.adapter.get_capabilities()
        if (
            target == StorageTier.GPU
            and handle is not None
            and handle.tier == StorageTier.CPU
            and caps.cpu_offloading
            and self.selection.selected != "mock"
        ):
            started = time.perf_counter()
            state = self.adapter.restore_cache(handle.cache_key)
            duration = (time.perf_counter() - started) * 1000.0
            if state is None:
                return {"status": "failed", "error": "no runtime cache state to restore"}
            self.lifecycle.begin_restore(address)
            self.lifecycle.complete_restore(address, target)
            handle.tier = target
            handle.state = self.lifecycle.get_state(address) or handle.state
            self.registry.update_handle(handle)
            native_record = TransferRecord(
                transfer_id=f"TRF_NATIVE_RESTORE_{int(started * 1000)}",
                cache_address=address,
                source_tier=StorageTier.CPU.value,
                dest_tier=target.value,
                status="completed",
                byte_count=handle.byte_size,
                duration_ms=duration,
                created_at=utc_now(),
                metadata={"path": "runtime_native", "runtime": self.selection.selected},
            )
            self.transfer.store_transfer(native_record)
            self.emitter(
                "KV_CACHE_RESTORE_COMPLETED",
                {
                    "cache_address": address, "source_tier": StorageTier.CPU.value,
                    "dest_tier": target.value, "byte_count": handle.byte_size,
                    "path": "runtime_native",
                },
            )
            return native_record.to_dict()
        if target == StorageTier.GPU:
            record = await self.transfer.restore_to_gpu(address)
        else:
            record = await self.transfer.restore_to_cpu(address)
        return record.to_dict()

    def invalidate(self, address: str, reason: str = "explicit_invalidation") -> bool:
        try:
            self.lifecycle.invalidate_cache(address, reason)
        except CacheStateError:
            return False
        self.emitter("KV_CACHE_INVALIDATED", {"cache_address": address, "reason": reason})
        return True

    def expire(self, address: str) -> bool:
        try:
            self.lifecycle.expire_cache(address)
        except CacheStateError:
            return False
        self.emitter("KV_CACHE_EXPIRED", {"cache_address": address})
        return True

    # -- materialization / provenance -------------------------------------
    def register_materialization(
        self,
        materialization_id: str,
        cache_address: str,
        prompt_fingerprint: str,
        page_ids: list[str],
        task_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.registry.register_materialization(
            materialization_id, cache_address, prompt_fingerprint,
            self.session_id, task_id or self.task_id, page_ids, metadata,
        )

    def caches_for_page(self, page_id: str) -> list[dict[str, Any]]:
        return self.registry.get_materialization_history(page_id)

    def materializations_for_prompt(self, prompt_fingerprint: str) -> list[dict[str, Any]]:
        return self.registry.get_cache_for_materialization(prompt_fingerprint)

    # -- predictive KV admission ------------------------------------------
    async def prefetch_caches(
        self,
        candidate_page_ids: list[str],
        active_manifest: CacheManifest | None = None,
        benefit_by_page: dict[str, float] | None = None,
    ) -> list[dict[str, Any]]:
        """Restore compatible caches implied by v0.2 semantic predictions.

        When no active manifest is supplied, the materialization's own manifest
        is self-validated and additionally checked against the current runtime
        identity. No cache is restored on semantic similarity alone.
        """
        outcomes: list[dict[str, Any]] = []
        runtime_caps = self.adapter.get_capabilities()
        for page_id in candidate_page_ids:
            for materialization in self.caches_for_page(page_id):
                address = materialization["cache_address"]
                cached_manifest = self.registry.get_manifest(address)
                if active_manifest is None and cached_manifest is None:
                    continue
                verdict = self.validate_reference(
                    address, active_manifest or cached_manifest
                )
                if (
                    active_manifest is None
                    and cached_manifest is not None
                    and verdict["valid"]
                    and (
                        cached_manifest.runtime_name != self.selection.selected
                        or not runtime_caps.in_process_reuse
                    )
                ):
                    verdict = {
                        "valid": False,
                        "reason": "runtime identity mismatch",
                        "verdict": CompatibilityVerdict(
                            CompatibilityResult.BACKEND_UNSUPPORTED,
                            ["runtime identity mismatch"],
                        ).to_dict(),
                    }
                decision: KVAdmissionDecision = self.admission.evaluate(
                    cache_address=address,
                    session_id=(
                        active_manifest.session_id if active_manifest
                        else (cached_manifest.session_id if cached_manifest else self.session_id)
                    ),
                    tenant_id=(
                        active_manifest.tenant_id if active_manifest
                        else (cached_manifest.tenant_id if cached_manifest else "default")
                    ),
                    compatibility=CompatibilityVerdict(
                        CompatibilityResult(verdict["verdict"]["result"]),
                        verdict["verdict"]["reasons"],
                    ) if verdict["verdict"] else CompatibilityVerdict(
                        CompatibilityResult.BACKEND_UNSUPPORTED,
                        [verdict["reason"]],
                    ),
                    benefit=(benefit_by_page or {}).get(page_id, 0.5),
                    available_bytes=self.settings.kv_gpu_cache_bytes or 64 * 1024 * 1024,
                    required_bytes=(self.registry.get_handle(address).byte_size
                                    if self.registry.get_handle(address) else 10**9),
                    context={"session_id": self.session_id},
                )
                if not decision.admitted:
                    outcomes.append({"cache_address": address, "status": "rejected", "reason": decision.reason})
                    continue
                self.emitter(
                    "KV_PREFETCH_SCHEDULED",
                    {"cache_address": address, "page_id": page_id, "score": decision.score},
                )
                result = await self.restore(address, StorageTier.GPU.value)
                outcomes.append({"cache_address": address, **result})
        return outcomes

    # -- observability -----------------------------------------------------
    def get_status(self) -> dict[str, Any]:
        snapshot = self.metrics.snapshot()
        snapshot.update(
            {
                "configuration": {
                    "enabled": self.settings.kv_cache_enabled,
                    "runtime": self.selection.selected,
                    "prefetch_mode": self.settings.kv_prefetch_mode,
                    "exact_compatibility": self.settings.kv_require_exact_compatibility,
                    "cross_session_reuse": self.settings.kv_allow_cross_session_reuse,
                },
                "objects": [h.to_dict() for h in self.registry.list_objects()],
                "lifecycle": self.lifecycle.status(),
                "admission": self.admission.get_statistics(),
                "residency": self.residency.statistics(),
                "selection": self.selection.to_dict(),
                "note": (
                    "GPU tier is simulated on CPU; byte accounting is real, "
                    "hardware latencies are not measured."
                    if self.gpu_capacity_is_simulated else "GPU capacity from operator override."
                ),
            }
        )
        return snapshot

    def format_status(self) -> str:
        return format_execution_memory(self.get_status())

    def get_statistics(self) -> dict[str, Any]:
        return {
            "cache": self.stats,
            "metrics": self.metrics.snapshot(),
            "admission": self.admission.get_statistics(),
        }

    def get_events(self, event_type: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        return self.emitter.list(event_type, limit)

    def get_transfers(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.transfer.list_transfers(limit)

    def shutdown(self) -> None:
        self.coordinator.shutdown(wait=False)
        self.adapter.shutdown()
