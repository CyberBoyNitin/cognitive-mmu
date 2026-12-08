"""Session, project and scope continuity for long-running agents (v0.4)."""
from __future__ import annotations

from typing import Any
from uuid import uuid4

from ..core.config import Settings
from ..memory.page import utc_now
from .episodic_memory import EpisodicMemory
from .event_store import EventStore
from .store import LifecycleStore

SCOPES = {
    "private_session", "user_private", "project_shared", "agent_private",
    "agent_group", "tenant_shared", "global_system",
}


class SessionManager:
    def __init__(
        self,
        store: LifecycleStore,
        events: EventStore,
        episodic: EpisodicMemory,
        settings: Settings | None = None,
    ) -> None:
        self.store = store
        self.events = events
        self.episodic = episodic
        self.settings = settings or Settings()

    def create_session(
        self, user_id: str = "", project_id: str = "", tenant_id: str = "default"
    ) -> dict[str, Any]:
        session_id = f"SES_{uuid4().hex[:10]}"
        self.store.insert(
            "sessions",
            session_id=session_id, user_id=user_id, project_id=project_id,
            tenant_id=tenant_id, started_at=utc_now(), status="ACTIVE", context_json={},
        )
        return {"session_id": session_id, "user_id": user_id, "project_id": project_id}

    def close_session(self, session_id: str) -> bool:
        return self.store.update(
            "sessions", "session_id", session_id, status="CLOSED", closed_at=utc_now()
        )

    def restore_session_context(self, session_id: str) -> dict[str, Any]:
        return {
            "session": self.store.get("sessions", "session_id", session_id) or {},
            "events": self.events.get_session_events(session_id),
            "episodes": self.episodic.list_episodes(session_id=session_id),
        }

    def create_project_scope(self, project_id: str, tenant_id: str = "default") -> dict[str, Any]:
        self.store.audit(
            "PROJECT_SCOPE_CREATED",
            {"project_id": project_id, "tenant_id": tenant_id, "scope": "project_shared"},
            utc_now(),
        )
        return {"project_id": project_id, "scope": "project_shared"}

    def get_sessions(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.store.rows("sessions", order="started_at DESC", limit=limit)
