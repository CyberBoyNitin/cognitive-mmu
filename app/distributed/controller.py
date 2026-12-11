"""Distributed Memory Fabric — central coordination layer."""
from __future__ import annotations

from typing import Any

from ..core.config import Settings
from ..memory_lifecycle.store import LifecycleStore
from .conflict import ConflictResolver
from .events import DistributedEventStore
from .models import MemoryExchange
from .protocol import MemoryExchangeProtocol
from .registry import DistributedMemoryRegistry
from .retrieval import DistributedRetrieval
from .scheduler import DistributedScheduler
from .sync import SyncManager


class DistributedMemoryFabric:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.registry = DistributedMemoryRegistry(store, self.settings)
        self.governance = self.registry.governance
        self.events = self.registry.events
        self.protocol = MemoryExchangeProtocol(self.registry, self.settings)
        self.sync = SyncManager(self.registry, self.settings)
        self.conflicts = ConflictResolver(self.registry, self.settings)
        self.retrieval = DistributedRetrieval(self.registry, self.settings)
        self.scheduler = DistributedScheduler(store, self.settings)

    def register_agent(self, agent_id: str, **kwargs: Any) -> dict[str, Any]:
        return self.registry.register_agent(agent_id, **kwargs).to_dict()

    def create_namespace(self, namespace_id: str, owner_agent_id: str, **kwargs: Any) -> dict[str, Any]:
        return self.registry.create_namespace(namespace_id, owner_agent_id, **kwargs).to_dict()

    def publish(
        self,
        namespace_id: str,
        owner_agent_id: str,
        content: str,
        semantic_descriptor: str = "",
        provenance: dict[str, Any] | None = None,
        confidence: float = 0.0,
        memory_id: str | None = None,
        descriptor: str = "",
    ) -> dict[str, Any]:
        return self.registry.publish_memory(
            namespace_id, owner_agent_id, content,
            semantic_descriptor or descriptor,
            provenance, confidence, memory_id=memory_id,
        ).to_dict()

    def exchange(self, operation: str, memory_id: str, source_agent_id: str, **kwargs: Any) -> dict[str, Any]:
        requester = kwargs.pop("requester_agent_id", source_agent_id)
        to_agent = kwargs.pop("to_agent_id", "")
        message = MemoryExchange(
            operation=operation, memory_id=memory_id,
            source_agent_id=source_agent_id,
            destination_scope=kwargs.pop("destination_scope", "team_shared"),
            **kwargs,
        )
        dispatch = {
            "PUBLISH_MEMORY": lambda: self.protocol.publish(message),
            "REQUEST_MEMORY": lambda: self.protocol.request(message, requester),
            "SHARE_MEMORY": lambda: self.protocol.share(message, source_agent_id, to_agent),
            "UPDATE_MEMORY": lambda: self.protocol.update(message),
            "REVOKE_ACCESS": lambda: self.protocol.revoke(message, to_agent),
            "ACKNOWLEDGE_MEMORY": lambda: self.protocol.acknowledge(message),
        }
        if operation not in dispatch:
            raise ValueError(f"Unsupported operation: {operation}")
        return dispatch[operation]()

    def search(self, query: str, agent_id: str, **kwargs: Any) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self.retrieval.search(query, agent_id, **kwargs)]

    def inspect(self, memory_id: str) -> dict[str, Any]:
        memory = self.registry.get_memory(memory_id)
        if memory is None:
            return {}
        namespace = self.registry.get_namespace(memory.namespace_id)
        sync_ops = self.store.rows(
            "dist_sync_operations", {"memory_id": memory_id}, limit=100
        )
        conflicts = [
            c for c in self.conflicts.list_conflicts()
            if c["memory_id"] == memory_id or c["other_memory_id"] == memory_id
        ]
        events = [
            e for e in self.events.list(limit=1000)
            if memory_id in str(e.get("payload_json", {}))
        ]
        return {
            "memory": memory.to_dict(),
            "namespace": namespace.to_dict() if namespace else {},
            "permissions": self.governance.permissions_for(memory_id),
            "sync_operations": sync_ops,
            "conflicts": conflicts,
            "events": events,
            "explanation": (
                f"Created by {memory.owner_agent_id} in {memory.namespace_id}; "
                f"version {memory.version}, sync={memory.sync_state}; "
                f"{len(events)} related events, {len(conflicts)} conflicts."
            ),
        }

    def status(self) -> dict[str, Any]:
        memories = self.store.rows("dist_memories", limit=10000)
        agents = self.store.rows("dist_agents", limit=10000)
        return {
            "enabled": self.settings.enable_distributed_memory,
            "agents": len(agents),
            "namespaces": len(self.store.rows("dist_namespaces", limit=10000)),
            "memories": len(memories),
            "by_sync_state": {
                state: sum(1 for m in memories if m["sync_state"] == state)
                for state in ("LOCAL", "SYNCED", "CONFLICTED")
            },
            "events": self.events.statistics(),
            "sync": self.sync.statistics(),
            "conflicts": len(self.conflicts.list_conflicts()),
            "retrieval": self.retrieval.statistics(),
            "scheduler": self.scheduler.statistics(),
        }

    def format_status(self) -> str:
        state = self.status()
        return "\n".join(
            [
                "COGNITIVE MMU v0.8 — DISTRIBUTED MEMORY FABRIC",
                f"  Agents: {state['agents']}",
                f"  Namespaces: {state['namespaces']}",
                f"  Memories: {state['memories']}",
                f"  Sync completed: {state['sync']['completed']}",
                f"  Conflicts: {state['conflicts']}",
                f"  Retrievals: {state['retrieval']['calls']}",
                f"  Events: {state['events']['total']}",
            ]
        )
