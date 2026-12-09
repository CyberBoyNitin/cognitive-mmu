"""Cross-modal entity/event graph with provenance-bearing edges."""
from __future__ import annotations

from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore

RELATIONSHIPS = {
    "SAME_ENTITY", "SAME_EVENT", "VISUALLY_RELATED", "TEMPORALLY_ADJACENT",
    "MENTIONS", "DEPICTS", "TRANSCRIBES", "REFERENCES", "EXPLAINS",
    "CONTRADICTS", "DERIVED_FROM", "PART_OF", "PRECEDES", "FOLLOWS",
    "SUPPORTED_BY",
}
ORIGINS = {
    "exact_metadata", "timestamp_alignment", "shared_document", "entity_resolution",
    "model_suggestion", "human_validation", "explicit_source_reference",
}


class CrossModalGraph:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()

    def add_cross_modal_relationship(
        self,
        source_node: str,
        target_node: str,
        relation_type: str,
        evidence_refs: list[str] | None = None,
        origin: str = "explicit_source_reference",
        confidence: float = 1.0,
        verification_state: str = "VERIFIED",
        **metadata: Any,
    ) -> dict[str, Any]:
        if not self.settings.enable_cross_modal_graph:
            raise RuntimeError("cross-modal graph disabled")
        if relation_type not in RELATIONSHIPS:
            raise ValueError(f"Invalid relationship: {relation_type}")
        if origin not in ORIGINS:
            raise ValueError(f"Invalid relationship origin: {origin}")
        if origin == "model_suggestion":
            verification_state = "UNVERIFIED"
        row = {
            "source_node": source_node, "target_node": target_node,
            "relation_type": relation_type, "evidence_refs_json": evidence_refs or [],
            "origin": origin, "confidence": max(0.0, min(1.0, confidence)),
            "verification_state": verification_state, "created_at": utc_now(),
            "metadata_json": metadata,
        }
        self.store.insert("cross_modal_relationships", **row)
        return row

    def _rows(self, node: str, field: str) -> list[dict[str, Any]]:
        return self.store.rows("cross_modal_relationships", {field: node}, limit=1000)

    def get_cross_modal_neighbors(self, node: str) -> list[dict[str, Any]]:
        outgoing = [
            {"node": r["target_node"], **r} for r in self._rows(node, "source_node")
        ]
        incoming = [
            {"node": r["source_node"], **r} for r in self._rows(node, "target_node")
        ]
        return outgoing + incoming

    def get_entity_evidence(self, entity_id: str) -> list[str]:
        refs: list[str] = []
        for row in self.get_cross_modal_neighbors(entity_id):
            refs.extend(row.get("evidence_refs", []) or [])
        return list(dict.fromkeys(refs))

    def get_event_timeline(self, asset_id: str) -> list[dict[str, Any]]:
        rows = self.store.rows("evidence_units", {"asset_id": asset_id}, limit=2000)
        timed = [r for r in rows if r.get("timestamp_start", -1) >= 0]
        return sorted(timed, key=lambda r: (r["timestamp_start"], r["evidence_id"]))

    def find_related_media(self, node: str) -> list[str]:
        return [r["node"] for r in self.get_cross_modal_neighbors(node)]

    def trace_cross_modal_lineage(self, node: str, depth: int = 8) -> list[str]:
        visited = {node}
        frontier = [node]
        lineage = []
        for _ in range(depth):
            nxt = []
            for current in frontier:
                for edge in self.get_cross_modal_neighbors(current):
                    if edge["node"] not in visited:
                        visited.add(edge["node"])
                        lineage.append(edge["node"])
                        nxt.append(edge["node"])
            if not nxt:
                break
            frontier = nxt
        return lineage

    def statistics(self) -> dict[str, Any]:
        rows = self.store.rows("cross_modal_relationships", limit=10000)
        by_type: dict[str, int] = {}
        for row in rows:
            by_type[row["relation_type"]] = by_type.get(row["relation_type"], 0) + 1
        return {
            "relationships": len(rows), "by_type": by_type,
            "unverified": sum(1 for r in rows if r["verification_state"] == "UNVERIFIED"),
        }
