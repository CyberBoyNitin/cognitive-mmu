"""Episodic memory: preserves what happened, with links to original events."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from .event_store import EventStore
from .store import LifecycleStore

_ENTITY_RE = re.compile(r"\b[A-Z][A-Za-z0-9_-]{2,}\b|\b[A-Z]{2,}-\d+\b")


@dataclass
class Episode:
    episode_id: str
    session_id: str
    task_id: str
    objective: str
    summary: str
    event_ids: list[str]
    entities: list[str]
    outcome: str
    success: bool
    lessons: str
    source_refs: list[str]
    lifecycle_state: str = "OBSERVED"
    created_at: str = ""
    completed_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id, "session_id": self.session_id,
            "task_id": self.task_id, "objective": self.objective,
            "summary": self.summary, "event_ids": self.event_ids,
            "entities": self.entities, "outcome": self.outcome,
            "success": self.success, "lessons": self.lessons,
            "source_refs": self.source_refs,
            "lifecycle_state": self.lifecycle_state,
            "created_at": self.created_at, "completed_at": self.completed_at,
        }


class EpisodicMemory:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()

    def create_episode(
        self,
        events: list[dict[str, Any]],
        session_id: str,
        task_id: str,
        objective: str,
        outcome: str = "",
        success: bool = False,
        lessons: str = "",
        summary: str | None = None,
        entities: list[str] | None = None,
    ) -> Episode:
        if not self.settings.enable_episodic_memory:
            raise RuntimeError("episodic memory disabled")
        texts = [str(e.get("content_reference", "")) for e in events]
        joined = " ".join(texts)
        detected = list(dict.fromkeys(_ENTITY_RE.findall(joined)))[:12]
        episode = Episode(
            episode_id=f"EPI_{self.store.next_sequence('episode'):06d}",
            session_id=session_id,
            task_id=task_id,
            objective=objective,
            summary=summary or " ".join(texts)[:400],
            event_ids=[str(e.get("event_id", "")) for e in events],
            entities=entities or detected,
            outcome=outcome,
            success=success,
            lessons=lessons,
            source_refs=[
                str(e.get("source_reference", "")) for e in events if e.get("source_reference")
            ],
            created_at=events[0].get("timestamp", utc_now()) if events else utc_now(),
            completed_at=utc_now(),
        )
        self.store.insert(
            "episodes",
            episode_id=episode.episode_id,
            session_id=episode.session_id,
            task_id=episode.task_id,
            objective=episode.objective,
            summary=episode.summary,
            entities_json=episode.entities,
            event_ids_json=episode.event_ids,
            outcome=episode.outcome,
            success=int(episode.success),
            lessons=episode.lessons,
            source_refs_json=episode.source_refs,
            created_at=episode.created_at,
            completed_at=episode.completed_at,
            lifecycle_state=episode.lifecycle_state,
            metadata_json={},
        )
        self.store.audit(
            "EPISODE_CREATED",
            {"episode_id": episode.episode_id, "session_id": session_id, "task_id": task_id},
            utc_now(),
        )
        return episode

    def get_episode(self, episode_id: str) -> dict[str, Any] | None:
        return self.store.get("episodes", "episode_id", episode_id)

    def list_episodes(
        self, session_id: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        where = {"session_id": session_id} if session_id else None
        return self.store.rows("episodes", where, "completed_at DESC", limit)

    def update_episode(self, episode_id: str, **fields: Any) -> bool:
        allowed = {"summary", "outcome", "success", "lessons", "lifecycle_state"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if "success" in updates:
            updates["success"] = int(bool(updates["success"]))
        updated = self.store.update("episodes", "episode_id", episode_id, **updates)
        if updated:
            self.store.audit(
                "EPISODE_UPDATED", {"episode_id": episode_id, "fields": list(updates)}, utc_now()
            )
        return updated

    @staticmethod
    def from_events(event_store: EventStore, task_id: str, objective: str, **kwargs: Any) -> Episode | None:
        events = event_store.get_task_events(task_id)
        if not events:
            return None
        session_id = events[0]["session_id"]
        return EpisodicMemory(event_store.store, event_store.settings).create_episode(
            events, session_id, task_id, objective, **kwargs
        )
