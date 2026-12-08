"""Contradiction detection and temporal/scoped resolution (v0.4)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from .semantic_memory import SemanticMemoryV2
from .store import LifecycleStore

CONFLICT_CATEGORIES = {
    "DIRECT_CONTRADICTION", "TEMPORAL_UPDATE", "SCOPE_DIFFERENCE",
    "SOURCE_DISAGREEMENT", "AMBIGUOUS_CONFLICT", "DUPLICATE_INFORMATION",
    "UNRESOLVED_CONFLICT",
}


@dataclass
class Conflict:
    conflict_id: str
    fact_a: str
    fact_b: str
    category: str
    resolution: str = "UNRESOLVED"
    reason: str = ""
    created_at: str = ""
    resolved_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


class ConflictResolution:
    def __init__(
        self,
        store: LifecycleStore,
        semantic: SemanticMemoryV2,
        settings: Settings | None = None,
    ) -> None:
        self.store = store
        self.semantic = semantic
        self.settings = settings or Settings()

    @staticmethod
    def _overlaps(a: dict[str, Any], b: dict[str, Any]) -> bool:
        a_until = a.get("valid_until") or "9999"
        b_until = b.get("valid_until") or "9999"
        a_from = a.get("valid_from") or "0000"
        b_from = b.get("valid_from") or "0000"
        return not (a_until < b_from or b_until < a_from)

    def detect_conflict(self, a: dict[str, Any], b: dict[str, Any]) -> bool:
        return (
            a.get("subject") == b.get("subject")
            and a.get("predicate") == b.get("predicate")
            and a.get("object") != b.get("object")
        )

    def classify_conflict(self, a: dict[str, Any], b: dict[str, Any]) -> str:
        if a.get("statement") == b.get("statement"):
            return "DUPLICATE_INFORMATION"
        if a.get("scope") != b.get("scope"):
            return "SCOPE_DIFFERENCE"
        if not self._overlaps(a, b) and a.get("recorded_at", "") < b.get("recorded_at", ""):
            return "TEMPORAL_UPDATE"
        if a.get("source_type") != b.get("source_type"):
            return "SOURCE_DISAGREEMENT"
        return "DIRECT_CONTRADICTION"

    def resolve_conflict(
        self,
        fact_a_id: str,
        fact_b_id: str,
        action: str = "supersede",
        reason: str = "",
    ) -> Conflict:
        a = self.semantic.get_fact(fact_a_id)
        b = self.semantic.get_fact(fact_b_id)
        if a is None or b is None:
            raise ValueError("both facts must exist")
        category = (
            self.classify_conflict(a, b)
            if self.detect_conflict(a, b) else "AMBIGUOUS_CONFLICT"
        )
        conflict = Conflict(
            conflict_id=f"CNF_{self.store.next_sequence('conflict'):06d}",
            fact_a=fact_a_id, fact_b=fact_b_id, category=category,
            created_at=utc_now(),
        )
        if category == "TEMPORAL_UPDATE" and action == "supersede":
            self.semantic.supersede_fact(fact_a_id, fact_b_id, reason or "temporal update")
            conflict.resolution = "SUPERSEDED_TEMPORALLY"
        elif category == "SCOPE_DIFFERENCE":
            conflict.resolution = "PRESERVED_BOTH_SCOPES"
        elif action == "preserve":
            conflict.resolution = "PRESERVED_BOTH"
        elif action == "supersede":
            self.semantic.supersede_fact(fact_a_id, fact_b_id, reason)
            conflict.resolution = "SUPERSEDED"
        else:
            conflict.resolution = "UNRESOLVED"
        conflict.reason = reason or category
        conflict.resolved_at = utc_now() if conflict.resolution != "UNRESOLVED" else ""
        self.store.insert(
            "conflicts",
            conflict_id=conflict.conflict_id, fact_a=conflict.fact_a,
            fact_b=conflict.fact_b, category=conflict.category,
            resolution=conflict.resolution, reason=conflict.reason,
            created_at=conflict.created_at, resolved_at=conflict.resolved_at,
            metadata_json={},
        )
        self.store.audit(
            "CONFLICT_DETECTED" if conflict.resolution == "UNRESOLVED" else "CONFLICT_RESOLVED",
            conflict.to_dict(),
            utc_now(),
        )
        return conflict

    def get_conflict_history(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.store.rows("conflicts", order="created_at DESC", limit=limit)
