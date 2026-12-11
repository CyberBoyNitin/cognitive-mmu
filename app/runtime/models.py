"""Unified memory record used by the public SDK."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..memory.page import utc_now

SCHEMA_VERSION = 1


@dataclass
class UnifiedMemoryRecord:
    memory_id: str
    namespace_id: str = "default"
    owner_id: str = ""
    agent_id: str = ""
    task_id: str = ""
    content_reference: str = ""
    semantic_descriptor: str = ""
    embedding_reference: str = ""
    memory_type: str = "SEMANTIC"
    source_id: str = ""
    provenance: dict[str, Any] = field(default_factory=dict)
    creation_timestamp: str = field(default_factory=utc_now)
    update_timestamp: str = field(default_factory=utc_now)
    last_accessed_timestamp: str = ""
    version: int = 1
    confidence: float = 0.0
    verification_status: str = "UNVERIFIED"
    temporal_validity: dict[str, Any] = field(default_factory=dict)
    access_policy: dict[str, Any] = field(default_factory=dict)
    storage_location: str = ""
    integrity_metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__}

    def to_row(self) -> dict[str, Any]:
        data = self.to_dict()
        for key in ("provenance", "temporal_validity", "access_policy", "integrity_metadata"):
            data[f"{key}_json"] = data.pop(key)
        return data

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "UnifiedMemoryRecord":
        fields = dict(row)
        for key in ("provenance", "temporal_validity", "access_policy", "integrity_metadata"):
            fields[key] = fields.pop(f"{key}_json", {}) or {}
        return cls(**{k: fields[k] for k in cls.__dataclass_fields__ if k in fields})
