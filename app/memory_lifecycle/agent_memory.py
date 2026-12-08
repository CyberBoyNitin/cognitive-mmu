"""Local multi-agent memory ownership and controlled sharing (v0.4)."""
from __future__ import annotations

from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from .governance import GovernanceEngine
from .store import LifecycleStore

SCOPES = {
    "private_session", "user_private", "project_shared", "agent_private",
    "agent_group", "tenant_shared", "global_system",
}


class AgentMemory:
    def __init__(
        self, store: LifecycleStore, settings: Settings | None = None,
        governance: GovernanceEngine | None = None,
    ) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.governance = governance or GovernanceEngine(store, self.settings)

    def create_agent(
        self,
        agent_id: str,
        owner_id: str,
        permissions: dict[str, bool] | None = None,
        scope: list[str] | None = None,
        tenant_id: str = "default",
    ) -> dict[str, Any]:
        if not self.settings.enable_multi_agent_memory:
            # A local single-agent simulation is still available.
            agent_id = agent_id or "agent"
        self.store.insert(
            "agents",
            agent_id=agent_id, owner_id=owner_id, tenant_id=tenant_id,
            permissions_json=permissions or {"read": True, "write": True},
            scope_json=scope or [self.settings.memory_default_scope],
            created_at=utc_now(),
        )
        return self.get_agent(agent_id)

    def get_agent(self, agent_id: str) -> dict[str, Any] | None:
        return self.store.get("agents", "agent_id", agent_id)

    def assign_agent_scope(self, agent_id: str, scope: str) -> bool:
        agent = self.get_agent(agent_id)
        if agent is None or scope not in SCOPES:
            return False
        scopes = list(agent.get("scope", []))
        if scope not in scopes:
            scopes.append(scope)
        return self.store.update("agents", "agent_id", agent_id, scope_json=scopes)

    def share_memory(
        self, memory_id: str, from_agent: str, to_agent: str, scope: str
    ) -> bool:
        allowed, reason = self.governance.authorize(self.get_agent(from_agent), "share", scope)
        if not allowed:
            self.store.audit(
                "MEMORY_ACCESS_DENIED",
                {"memory_id": memory_id, "agent": from_agent, "reason": reason},
                utc_now(),
            )
            return False
        self.store.insert(
            "memory_access",
            memory_id=memory_id, agent_id=to_agent, session_id="", action="share",
            allowed=1, reason=f"shared_by:{from_agent}", timestamp=utc_now(),
        )
        self.store.audit(
            "MEMORY_SHARED",
            {"memory_id": memory_id, "from": from_agent, "to": to_agent, "scope": scope},
            utc_now(),
        )
        return True

    def revoke_memory_access(self, memory_id: str, agent_id: str) -> bool:
        rows = self.store.rows(
            "memory_access", {"memory_id": memory_id, "agent_id": agent_id}, limit=100
        )
        for row in rows:
            self.store.update(
                "memory_access", "id", row["id"], allowed=0, reason="revoked"
            )
        self.store.audit(
            "MEMORY_ACCESS_REVOKED", {"memory_id": memory_id, "agent_id": agent_id}, utc_now()
        )
        return bool(rows)

    def get_accessible_memories(self, agent_id: str, scope: str | None = None) -> list[dict[str, Any]]:
        agent = self.get_agent(agent_id)
        if agent is None:
            return []
        allowed, _ = self.governance.authorize(agent, "read", scope or self.settings.memory_default_scope)
        if not allowed:
            return []
        grants = self.store.rows(
            "memory_access", {"agent_id": agent_id}, limit=1000
        )
        return [
            {"memory_id": g["memory_id"], "action": g["action"]}
            for g in grants if g.get("allowed")
        ]
