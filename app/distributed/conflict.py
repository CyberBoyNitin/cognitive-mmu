"""Cross-agent conflict detection and documented resolution policies."""
from __future__ import annotations

from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore
from .models import DistributedMemory
from .registry import DistributedMemoryRegistry

CATEGORIES = {
    "DUPLICATE_INFORMATION", "VERSION_CONFLICT", "CONTRADICTORY_FACT",
    "OUTDATED_INFORMATION", "DIFFERENT_INTERPRETATION",
}
POLICIES = {
    "latest_verified", "source_authority", "evidence_strength",
    "human_approval", "preserve_both",
}


class ConflictResolver:
    def __init__(
        self, registry: DistributedMemoryRegistry, settings: Settings | None = None
    ) -> None:
        self.registry = registry
        self.store = registry.store
        self.settings = settings or Settings()
        self.authority: dict[str, int] = {}

    def detect(
        self, first: DistributedMemory, second: DistributedMemory
    ) -> str | None:
        if first.memory_id == second.memory_id:
            return "VERSION_CONFLICT" if first.version != second.version else None
        if first.semantic_descriptor == second.semantic_descriptor:
            if first.content_reference == second.content_reference:
                return "DUPLICATE_INFORMATION"
            return "CONTRADICTORY_FACT"
        if first.version != second.version:
            return "OUTDATED_INFORMATION"
        return "DIFFERENT_INTERPRETATION"

    def record_conflict(
        self, first: DistributedMemory, second: DistributedMemory, detected_by: str
    ) -> dict[str, Any] | None:
        category = self.detect(first, second)
        if category is None:
            return None
        conflict_id = f"DCF_{self.store.next_sequence('dist_conflict'):06d}"
        record = {
            "conflict_id": conflict_id, "memory_id": first.memory_id,
            "other_memory_id": second.memory_id, "category": category,
            "detected_by": detected_by,
            "resolution_policy": self.settings.distributed_conflict_policy,
            "resolution": "UNRESOLVED", "created_at": utc_now(),
            "resolved_at": "", "metadata_json": {
                "version_a": first.version, "version_b": second.version,
                "confidence_a": first.confidence, "confidence_b": second.confidence,
            },
        }
        self.store.insert("dist_conflicts", **record)
        self.registry.events.emit(
            "MEMORY_CONFLICT_DETECTED",
            {"conflict_id": conflict_id, "category": category, "detected_by": detected_by},
        )
        return record

    def resolve(
        self,
        conflict_id: str,
        policy: str | None = None,
        preferred_memory_id: str = "",
    ) -> dict[str, Any]:
        row = self.store.get("dist_conflicts", "conflict_id", conflict_id)
        if row is None:
            return {"resolved": False, "reason": "unknown conflict"}
        policy = policy or row["resolution_policy"]
        if policy not in POLICIES:
            return {"resolved": False, "reason": "unknown policy"}
        first = self.registry.get_memory(row["memory_id"])
        second = self.registry.get_memory(row["other_memory_id"])
        if first is None or second is None:
            return {"resolved": False, "reason": "missing memory"}

        winner = first
        if policy == "latest_verified":
            winner = first if first.timestamp >= second.timestamp else second
        elif policy == "source_authority":
            authority = self.authority
            winner = (
                first if authority.get(first.owner_agent_id, 0)
                >= authority.get(second.owner_agent_id, 0) else second
            )
        elif policy == "evidence_strength":
            winner = first if first.confidence >= second.confidence else second
        elif policy == "human_approval":
            winner = (
                self.registry.get_memory(preferred_memory_id) or first
            )
        resolution = (
            "PRESERVED_BOTH" if policy == "preserve_both"
            else f"WINNER:{winner.memory_id}"
        )
        self.store.update(
            "dist_conflicts", "conflict_id", conflict_id,
            resolution=resolution, resolved_at=utc_now(), resolution_policy=policy,
        )
        for memory in (first, second):
            self.store.update(
                "dist_memories", "memory_id", memory.memory_id,
                metadata_json={
                    **memory.metadata,
                    "conflict_id": conflict_id,
                    "conflict_resolution": resolution,
                },
            )
        self.registry.events.emit(
            "MEMORY_CONFLICT_RESOLVED",
            {"conflict_id": conflict_id, "policy": policy, "resolution": resolution},
        )
        return {
            "resolved": True, "conflict_id": conflict_id, "policy": policy,
            "resolution": resolution, "preserved": policy == "preserve_both",
        }

    def list_conflicts(self, unresolved_only: bool = False) -> list[dict[str, Any]]:
        rows = self.store.rows("dist_conflicts", limit=1000)
        if unresolved_only:
            rows = [r for r in rows if r["resolution"] == "UNRESOLVED"]
        return rows
