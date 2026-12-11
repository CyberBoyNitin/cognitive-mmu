"""Validated memory-exchange protocol operations."""
from __future__ import annotations

from typing import Any

from ..core.config import Settings
from ..memory_lifecycle.store import LifecycleStore
from .models import MemoryExchange
from .registry import DistributedMemoryRegistry


class MemoryExchangeProtocol:
    def __init__(
        self, registry: DistributedMemoryRegistry, settings: Settings | None = None
    ) -> None:
        self.registry = registry
        self.settings = settings or Settings()

    def _expected(self, exchange: MemoryExchange, operation: str) -> None:
        exchange.validate()
        if exchange.operation != operation:
            raise ValueError(
                f"Expected {operation}, got {exchange.operation}"
            )

    def publish(self, exchange: MemoryExchange) -> dict[str, Any]:
        self._expected(exchange, "PUBLISH_MEMORY")
        memory = self.registry.publish_memory(
            namespace_id=exchange.destination_scope,
            owner_agent_id=exchange.source_agent_id,
            content_reference=exchange.content_reference,
            semantic_descriptor=exchange.semantic_descriptor,
            provenance=exchange.provenance,
            confidence=exchange.confidence,
            access_policy=exchange.access_policy,
            memory_id=exchange.memory_id,
        )
        return memory.to_dict()

    def request(self, exchange: MemoryExchange, requester_agent_id: str) -> dict[str, Any]:
        self._expected(exchange, "REQUEST_MEMORY")
        allowed, reason = self.registry.governance.authorize(
            requester_agent_id, exchange.memory_id, "read"
        )
        if not allowed:
            return {"allowed": False, "reason": reason, "memory_id": exchange.memory_id}
        memory = self.registry.get_memory(exchange.memory_id)
        return {
            "allowed": True, "reason": reason,
            "memory": memory.to_dict() if memory else None,
        }

    def share(
        self, exchange: MemoryExchange, from_agent_id: str, to_agent_id: str
    ) -> dict[str, Any]:
        self._expected(exchange, "SHARE_MEMORY")
        allowed, reason = self.registry.governance.authorize(
            from_agent_id, exchange.memory_id, "share"
        )
        if not allowed:
            return {"shared": False, "reason": reason}
        granted = self.registry.governance.grant(
            exchange.memory_id, to_agent_id, "read", from_agent_id
        )
        self.registry.events.emit(
            "MEMORY_SHARED",
            {
                "memory_id": exchange.memory_id, "from": from_agent_id,
                "to": to_agent_id, "scope": exchange.destination_scope,
            },
        )
        return {"shared": granted, "reason": "explicit grant"}

    def update(self, exchange: MemoryExchange) -> dict[str, Any]:
        self._expected(exchange, "UPDATE_MEMORY")
        memory = self.registry.update_memory(
            exchange.memory_id, exchange.content_reference, exchange.version,
            exchange.source_agent_id,
            semantic_descriptor=exchange.semantic_descriptor,
            confidence=exchange.confidence,
        )
        return {"updated": memory is not None, "memory": memory.to_dict() if memory else None}

    def revoke(
        self, exchange: MemoryExchange, target_agent_id: str, permission: str = "read"
    ) -> dict[str, Any]:
        self._expected(exchange, "REVOKE_ACCESS")
        removed = self.registry.governance.revoke(
            exchange.memory_id, target_agent_id, permission
        )
        self.registry.events.emit(
            "MEMORY_REVOKED",
            {"memory_id": exchange.memory_id, "agent_id": target_agent_id},
        )
        return {"revoked": removed}

    def acknowledge(self, exchange: MemoryExchange) -> dict[str, Any]:
        self._expected(exchange, "ACKNOWLEDGE_MEMORY")
        return {
            "acknowledged": True,
            "event": self.registry.events.emit(
                "MEMORY_SYNC_COMPLETED",
                {"memory_id": exchange.memory_id, "agent_id": exchange.source_agent_id},
            ),
        }
