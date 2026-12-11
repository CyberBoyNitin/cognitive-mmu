"""Distributed memory registry: ownership, versions, provenance, integrity."""
from __future__ import annotations

import hashlib
from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore
from .events import DistributedEventStore
from .governance import DistributedGovernance
from .models import AgentIdentity, DistributedMemory, Namespace


class DistributedMemoryRegistry:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.governance = DistributedGovernance(store, self.settings)
        self.events = DistributedEventStore(store)

    def register_agent(
        self,
        agent_id: str,
        owner_id: str = "",
        role: str = "worker",
        tenant_id: str = "default",
        capabilities: list[str] | None = None,
    ) -> AgentIdentity:
        agent = AgentIdentity(
            agent_id=agent_id, owner_id=owner_id, role=role,
            tenant_id=tenant_id, capabilities=list(capabilities or []),
        )
        data = agent.to_dict()
        data["capabilities_json"] = data.pop("capabilities")
        data["metadata_json"] = data.pop("metadata", {})
        self.store.insert("dist_agents", **data)
        self.events.emit("AGENT_REGISTERED", agent.to_dict())
        return agent

    def get_agent(self, agent_id: str) -> AgentIdentity | None:
        row = self.store.get("dist_agents", "agent_id", agent_id)
        if not row:
            return None
        fields = {k: row[k] for k in AgentIdentity.__dataclass_fields__ if k in row}
        return AgentIdentity(**fields)

    def create_namespace(
        self,
        namespace_id: str,
        owner_agent_id: str,
        scope: str | None = None,
        tenant_id: str = "default",
        access_policy: dict[str, Any] | None = None,
    ) -> Namespace:
        namespace = Namespace(
            namespace_id=namespace_id, owner_agent_id=owner_agent_id,
            tenant_id=tenant_id, scope=scope or self.settings.distributed_default_scope,
            access_policy=access_policy or {},
        )
        data = namespace.to_dict()
        data["access_policy_json"] = data.pop("access_policy")
        data["metadata_json"] = data.pop("metadata", {})
        self.store.insert("dist_namespaces", **data)
        return namespace

    def get_namespace(self, namespace_id: str) -> Namespace | None:
        row = self.store.get("dist_namespaces", "namespace_id", namespace_id)
        if not row:
            return None
        fields = {k: row[k] for k in Namespace.__dataclass_fields__ if k in row}
        return Namespace(**fields)

    @staticmethod
    def integrity(content: str, descriptor: str) -> str:
        return hashlib.sha256(f"{content}|{descriptor}".encode()).hexdigest()

    def publish_memory(
        self,
        namespace_id: str,
        owner_agent_id: str,
        content_reference: str,
        semantic_descriptor: str = "",
        provenance: dict[str, Any] | None = None,
        confidence: float = 0.0,
        access_policy: dict[str, Any] | None = None,
        memory_id: str | None = None,
    ) -> DistributedMemory:
        namespace = self.get_namespace(namespace_id)
        if namespace is None:
            raise ValueError(f"Unknown namespace: {namespace_id}")
        memory = DistributedMemory(
            memory_id=memory_id or f"DMEM_{self.store.next_sequence('distributed_memory'):06d}",
            namespace_id=namespace_id, owner_agent_id=owner_agent_id,
            content_reference=content_reference,
            semantic_descriptor=semantic_descriptor,
            provenance=provenance or {"owner": owner_agent_id},
            confidence=confidence, access_policy=access_policy or {},
            integrity_hash=self.integrity(content_reference, semantic_descriptor),
        )
        data = memory.to_dict()
        data["provenance_json"] = data.pop("provenance")
        data["access_policy_json"] = data.pop("access_policy")
        data["metadata_json"] = data.pop("metadata")
        self.store.insert("dist_memories", **data)
        self.events.emit("MEMORY_PUBLISHED", memory.to_dict())
        return memory

    def get_memory(self, memory_id: str) -> DistributedMemory | None:
        row = self.store.get("dist_memories", "memory_id", memory_id)
        if not row:
            return None
        fields = {k: row[k] for k in DistributedMemory.__dataclass_fields__ if k in row}
        return DistributedMemory(**fields)

    def update_memory(
        self, memory_id: str, content_reference: str, expected_version: int,
        owner_agent_id: str, **fields: Any,
    ) -> DistributedMemory | None:
        memory = self.get_memory(memory_id)
        if memory is None:
            return None
        if memory.owner_agent_id != owner_agent_id:
            allowed, _ = self.governance.authorize(owner_agent_id, memory_id, "write")
            if not allowed:
                return None
        if memory.version != expected_version:
            return None  # optimistic concurrency: stale update rejected
        allowed = {"semantic_descriptor", "confidence", "sync_state"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        updates.update(
            {
                "content_reference": content_reference,
                "version": memory.version + 1,
                "timestamp": utc_now(),
                "integrity_hash": self.integrity(
                    content_reference,
                    updates.get("semantic_descriptor", memory.semantic_descriptor),
                ),
            }
        )
        self.store.update("dist_memories", "memory_id", memory_id, **updates)
        self.events.emit(
            "MEMORY_UPDATED",
            {"memory_id": memory_id, "version": updates["version"], "by": owner_agent_id},
        )
        return self.get_memory(memory_id)

    def list_memories(self, namespace_id: str | None = None, limit: int = 200) -> list[DistributedMemory]:
        rows = self.store.rows(
            "dist_memories", {"namespace_id": namespace_id} if namespace_id else None,
            "timestamp DESC", limit,
        )
        return [DistributedMemory(**{k: r[k] for k in DistributedMemory.__dataclass_fields__ if k in r}) for r in rows]

    def set_sync_state(self, memory_id: str, state: str) -> None:
        self.store.update("dist_memories", "memory_id", memory_id, sync_state=state)
