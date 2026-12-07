"""Shared enums and small value types for execution memory."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class StorageTier(str, Enum):
    GPU = "L1_GPU"
    CPU = "L2_CPU"
    NVME = "L3_NVME"


class CacheState(str, Enum):
    ALLOCATED = "ALLOCATED"
    PREFILLING = "PREFILLING"
    ACTIVE = "ACTIVE"
    HOT = "HOT"
    OFFLOADING = "OFFLOADING"
    OFFLOADED = "OFFLOADED"
    RESTORING = "RESTORING"
    EVICTION_PENDING = "EVICTION_PENDING"
    EVICTED = "EVICTED"
    INVALID = "INVALID"
    EXPIRED = "EXPIRED"
    ERROR = "ERROR"


class CompatibilityResult(str, Enum):
    EXACT_MATCH = "EXACT_MATCH"
    SUPPORTED_CONVERSION = "SUPPORTED_CONVERSION"
    POSITION_INCOMPATIBLE = "POSITION_INCOMPATIBLE"
    MODEL_INCOMPATIBLE = "MODEL_INCOMPATIBLE"
    TOKENIZER_INCOMPATIBLE = "TOKENIZER_INCOMPATIBLE"
    DTYPE_INCOMPATIBLE = "DTYPE_INCOMPATIBLE"
    LAYOUT_INCOMPATIBLE = "LAYOUT_INCOMPATIBLE"
    ADAPTER_INCOMPATIBLE = "ADAPTER_INCOMPATIBLE"
    BACKEND_UNSUPPORTED = "BACKEND_UNSUPPORTED"
    VERSION_INCOMPATIBLE = "VERSION_INCOMPATIBLE"
    NAMESPACE_DENIED = "NAMESPACE_DENIED"


@dataclass
class CompatibilityVerdict:
    result: CompatibilityResult
    reasons: list[str] = field(default_factory=list)

    @property
    def reusable(self) -> bool:
        return self.result in {
            CompatibilityResult.EXACT_MATCH,
            CompatibilityResult.SUPPORTED_CONVERSION,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "result": self.result.value,
            "reasons": self.reasons,
            "reusable": self.reusable,
        }


@dataclass
class CacheCapabilities:
    runtime: str
    runtime_version: str = "unknown"
    gpu_cache_access: bool = False
    cpu_offloading: bool = False
    nvme_offloading: bool = False
    prefix_reuse: bool = False
    arbitrary_block_relocation: bool = False
    attention_inspection: bool = False
    cache_export: str = "unsupported"
    cache_import: str = "unsupported"
    in_process_reuse: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "runtime": self.runtime,
            "runtime_version": self.runtime_version,
            "gpu_cache_access": self.gpu_cache_access,
            "cpu_offloading": self.cpu_offloading,
            "nvme_offloading": self.nvme_offloading,
            "prefix_reuse": self.prefix_reuse,
            "arbitrary_block_relocation": self.arbitrary_block_relocation,
            "attention_inspection": self.attention_inspection,
            "cache_export": self.cache_export,
            "cache_import": self.cache_import,
            "in_process_reuse": self.in_process_reuse,
            "notes": self.notes,
        }

    def format_report(self) -> str:
        yes = lambda value: "supported" if value else "unsupported"  # noqa: E731
        return "\n".join(
            [
                "KV BACKEND CAPABILITIES",
                f"Runtime: {self.runtime} ({self.runtime_version})",
                f"GPU cache access: {yes(self.gpu_cache_access)}",
                f"CPU offloading: {yes(self.cpu_offloading)}",
                f"NVMe offloading: {yes(self.nvme_offloading)}",
                f"Prefix reuse: {yes(self.prefix_reuse)}",
                f"Arbitrary block relocation: {yes(self.arbitrary_block_relocation)}",
                f"Attention inspection: {yes(self.attention_inspection)}",
                f"Cache export: {self.cache_export}",
                f"Cache import: {self.cache_import}",
                *(f"Note: {note}" for note in self.notes),
            ]
        )


@dataclass
class TransferRecord:
    transfer_id: str
    cache_address: str
    source_tier: str
    dest_tier: str
    status: str = "queued"
    byte_count: int = 0
    duration_ms: float = 0.0
    created_at: str = ""
    error: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "transfer_id": self.transfer_id,
            "cache_address": self.cache_address,
            "source_tier": self.source_tier,
            "dest_tier": self.dest_tier,
            "status": self.status,
            "byte_count": self.byte_count,
            "duration_ms": round(self.duration_ms, 3),
            "created_at": self.created_at,
            "error": self.error,
            "metadata": self.metadata,
        }
