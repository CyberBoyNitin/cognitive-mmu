"""Typed schemas for the v0.8 memory-exchange protocol."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..memory.page import utc_now

OPERATIONS = {
    "PUBLISH_MEMORY", "REQUEST_MEMORY", "SHARE_MEMORY", "UPDATE_MEMORY",
    "REVOKE_ACCESS", "ACKNOWLEDGE_MEMORY", "RESOLVE_CONFLICT",
}


@dataclass
class AgentIdentity:
    agent_id: str
    owner_id: str = ""
    role: str = "worker"
    tenant_id: str = "default"
    capabilities: list[str] = field(default_factory=list)
    joined_at: str = field(default_factory=utc_now)
    status: str = "ACTIVE"

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


@dataclass
class Namespace:
    namespace_id: str
    owner_agent_id: str
    tenant_id: str = "default"
    scope: str = "private_agent"
    access_policy: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


@dataclass
class DistributedMemory:
    memory_id: str
    namespace_id: str
    owner_agent_id: str
    content_reference: str = ""
    semantic_descriptor: str = ""
    provenance: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    version: int = 1
    timestamp: str = field(default_factory=utc_now)
    access_policy: dict[str, Any] = field(default_factory=dict)
    sync_state: str = "LOCAL"
    integrity_hash: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


@dataclass
class MemoryExchange:
    operation: str
    memory_id: str
    source_agent_id: str
    destination_scope: str = "team_shared"
    task_id: str = ""
    content_reference: str = ""
    semantic_descriptor: str = ""
    provenance: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    version: int = 1
    timestamp: str = field(default_factory=utc_now)
    access_policy: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.operation not in OPERATIONS:
            raise ValueError(f"Unsupported memory operation: {self.operation}")
        if not self.memory_id or not self.source_agent_id:
            raise ValueError("memory_id and source_agent_id are required")

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


@dataclass
class DistributedRetrievalResult:
    memory_id: str
    owner_agent_id: str
    namespace_id: str
    content_reference: str
    semantic_descriptor: str
    provenance: dict[str, Any]
    score: float
    reason: str
    strategy: str

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__
