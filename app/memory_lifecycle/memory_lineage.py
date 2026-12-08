"""Memory dependency and lineage graph (v0.4)."""
from __future__ import annotations

from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from .store import LifecycleStore

RELATIONS = {
    "DERIVED_FROM", "SUPPORTED_BY", "SUPERSEDES", "CONTRADICTS", "SUMMARIZES",
    "ABSTRACTED_FROM", "VALIDATED_BY", "USED_BY_PROCEDURE", "INVALIDATED_BY",
    "RELATED_TO",
}


class MemoryLineage:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()

    def add_dependency(
        self, parent_id: str, child_id: str, relation: str, metadata: dict[str, Any] | None = None
    ) -> None:
        if not self.settings.enable_memory_lineage:
            return
        if relation not in RELATIONS:
            raise ValueError(f"Invalid lineage relation: {relation}")
        self.store.insert(
            "memory_lineage",
            parent_id=parent_id, child_id=child_id, relation=relation,
            metadata_json=metadata or {}, created_at=utc_now(),
        )

    def get_lineage(self, memory_id: str) -> dict[str, Any]:
        rows = self.store.rows("memory_lineage", limit=10000)
        return {
            "memory_id": memory_id,
            "ancestors": [r for r in rows if r["child_id"] == memory_id],
            "descendants": [r for r in rows if r["parent_id"] == memory_id],
        }

    def get_dependents(self, memory_id: str) -> list[str]:
        rows = self.store.rows("memory_lineage", limit=10000)
        dependents: set[str] = set()
        frontier = [memory_id]
        seen = {memory_id}
        for _ in range(10):
            children = [
                r["child_id"] for r in rows
                if r["parent_id"] in frontier and r["child_id"] not in seen
            ]
            if not children:
                break
            dependents.update(children)
            seen.update(children)
            frontier = children
        return sorted(dependents)

    def trace_to_sources(self, memory_id: str, max_depth: int = 10) -> list[str]:
        rows = self.store.rows("memory_lineage", limit=10000)
        sources: list[str] = []
        frontier = [memory_id]
        seen = {memory_id}
        for _ in range(max_depth):
            parents = [
                r["parent_id"] for r in rows
                if r["child_id"] in frontier and r["parent_id"] not in seen
            ]
            if not parents:
                break
            sources.extend(parents)
            seen.update(parents)
            frontier = parents
        return list(dict.fromkeys(sources))

    def invalidate_derived_memory(self, memory_id: str, reason: str) -> list[str]:
        affected = self.get_dependents(memory_id)
        for child in affected:
            self.store.update(
                "memory_states", "memory_id", child,
                lifecycle_state="DORMANT", updated_at=utc_now(),
            )
        self.store.audit(
            "MEMORY_LINEAGE_INVALIDATED",
            {"source": memory_id, "affected": affected, "reason": reason},
            utc_now(),
        )
        return affected

    def restore_previous_version(self, memory_id: str) -> bool:
        rows = self.store.rows("semantic_facts", {"superseded_by": memory_id}, limit=10)
        if not rows:
            return False
        previous = rows[0]["fact_id"]
        updated = self.store.update(
            "semantic_facts", "fact_id", previous, lifecycle_state="ACTIVE"
        )
        if updated:
            self.store.update(
                "memory_states", "memory_id", previous,
                lifecycle_state="ACTIVE", updated_at=utc_now(),
            )
            self.store.audit(
                "MEMORY_ROLLBACK",
                {"restored": previous, "superseded_by": memory_id},
                utc_now(),
            )
        return updated
