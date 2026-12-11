"""Deterministic RBAC and namespace isolation for distributed memory."""
from __future__ import annotations

from typing import Any

from ..core.config import Settings
from ..memory_lifecycle.store import LifecycleStore
from ..memory.page import utc_now


class DistributedGovernance:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()

    def grant(
        self, memory_id: str, agent_id: str, permission: str, granted_by: str
    ) -> bool:
        if permission not in {"read", "write", "share"}:
            return False
        self.store.insert(
            "dist_permissions",
            memory_id=memory_id, agent_id=agent_id, permission=permission,
            granted_by=granted_by, granted_at=utc_now(),
        )
        self.store.audit(
            "DIST_PERMISSION_GRANTED",
            {"memory_id": memory_id, "agent_id": agent_id, "permission": permission},
            utc_now(),
        )
        return True

    def revoke(self, memory_id: str, agent_id: str, permission: str | None = None) -> int:
        rows = self.store.rows("dist_permissions", {"memory_id": memory_id}, limit=1000)
        removed = 0
        for row in rows:
            if row["agent_id"] == agent_id and (permission is None or row["permission"] == permission):
                self._delete_grant(memory_id, agent_id, row["permission"])
                removed += 1
        self.store.audit(
            "DIST_PERMISSION_REVOKED",
            {"memory_id": memory_id, "agent_id": agent_id, "removed": removed},
            utc_now(),
        )
        return removed

    def _delete_grant(self, memory_id: str, agent_id: str, permission: str) -> None:
        with self.store._lock:
            self.store._conn.execute(
                "DELETE FROM dist_permissions WHERE memory_id=? AND agent_id=? AND permission=?",
                (memory_id, agent_id, permission),
            )
            self.store._conn.commit()

    def authorize(
        self, agent_id: str, memory_id: str, permission: str
    ) -> tuple[bool, str]:
        if not self.settings.enable_distributed_memory:
            return False, "distributed memory disabled"
        memory = self.store.get("dist_memories", "memory_id", memory_id)
        if memory is None:
            return False, "unknown memory"
        if memory["owner_agent_id"] == agent_id:
            return True, "owner"
        agent = self.store.get("dist_agents", "agent_id", agent_id)
        if agent is None or agent["status"] != "ACTIVE":
            return False, "unknown or inactive agent"
        if agent["tenant_id"] != self._memory_tenant(memory):
            return False, "tenant mismatch"
        grants = self.store.rows(
            "dist_permissions",
            {"memory_id": memory_id, "agent_id": agent_id, "permission": permission},
            limit=1,
        )
        if not grants:
            return False, f"missing {permission} grant"
        return True, "explicit grant"

    def _memory_tenant(self, memory: dict[str, Any]) -> str:
        namespace = self.store.get(
            "dist_namespaces", "namespace_id", memory["namespace_id"]
        )
        return namespace["tenant_id"] if namespace else "default"

    def permissions_for(self, memory_id: str) -> list[dict[str, Any]]:
        return self.store.rows("dist_permissions", {"memory_id": memory_id}, limit=1000)
