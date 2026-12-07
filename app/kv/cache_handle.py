"""Virtual cache addresses and handles."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .cache_types import CacheState, StorageTier

_ADDRESS_RE = re.compile(r"^CMMU_KV_\d{6,}$")


@dataclass(frozen=True)
class KVCacheAddress:
    value: str

    def __str__(self) -> str:
        return self.value

    @classmethod
    def from_sequence(cls, sequence: int) -> "KVCacheAddress":
        return cls(f"CMMU_KV_{sequence:06d}")

    @classmethod
    def parse(cls, value: str) -> "KVCacheAddress":
        if not _ADDRESS_RE.match(value or ""):
            raise ValueError(f"Invalid virtual cache address: {value!r}")
        return cls(value)


@dataclass
class KVCacheHandle:
    """Bookkeeping for one logical cache object (never raw tensor exposure)."""

    cache_address: KVCacheAddress
    object_id: str
    cache_key: str
    token_fingerprint: str
    prefix_fingerprint: str
    model_fingerprint: str
    position_start: int
    position_end: int
    tier: StorageTier = StorageTier.GPU
    state: CacheState = CacheState.ALLOCATED
    semantic_page_ids: list[str] = field(default_factory=list)
    session_id: str = ""
    tenant_id: str = "default"
    integrity_checksum: str = ""
    byte_size: int = 0
    created_at: str = ""
    last_accessed: str = ""
    reuse_count: int = 0
    version: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_payload: bool = False) -> dict[str, Any]:
        data = {
            "cache_address": str(self.cache_address),
            "object_id": self.object_id,
            "cache_key": self.cache_key,
            "token_fingerprint": self.token_fingerprint,
            "prefix_fingerprint": self.prefix_fingerprint,
            "model_fingerprint": self.model_fingerprint,
            "position_start": self.position_start,
            "position_end": self.position_end,
            "tier": self.tier.value,
            "state": self.state.value,
            "semantic_page_ids": list(self.semantic_page_ids),
            "session_id": self.session_id,
            "tenant_id": self.tenant_id,
            "integrity_checksum": self.integrity_checksum,
            "byte_size": self.byte_size,
            "created_at": self.created_at,
            "last_accessed": self.last_accessed,
            "reuse_count": self.reuse_count,
            "version": self.version,
            "metadata": dict(self.metadata),
        }
        if not include_payload:
            data.pop("cache_key", None)
        return data
