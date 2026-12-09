"""Predictive multimodal prefetch with strict speculation budgets."""
from __future__ import annotations

from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore
from .cross_modal_graph import CrossModalGraph
from .temporal_memory import TemporalMemory


class MultimodalPrefetcher:
    def __init__(
        self,
        store: LifecycleStore,
        graph: CrossModalGraph,
        temporal: TemporalMemory,
        settings: Settings | None = None,
    ) -> None:
        self.store = store
        self.graph = graph
        self.temporal = temporal
        self.settings = settings or Settings()
        self.stats = {"scheduled": 0, "used": 0, "wasted": 0}

    def predict_next(self, evidence_id: str, top_k: int | None = None) -> list[dict[str, Any]]:
        if not self.settings.enable_multimodal_prefetch:
            return []
        budget = top_k or self.max_prefetch()
        row = self.store.get("evidence_units", "evidence_id", evidence_id)
        if not row:
            return []
        candidates: dict[str, dict[str, Any]] = {}
        for neighbor in self.graph.get_cross_modal_neighbors(evidence_id):
            node = neighbor["node"]
            candidate_row = self.store.get("evidence_units", "evidence_id", node)
            if candidate_row:
                candidates[node] = {
                    "evidence_id": node, "reason": "graph_neighbor",
                    "score": float(neighbor.get("confidence", 0.5)),
                }
        for event in self.temporal.query_range(
            float(row.get("timestamp_start", 0)) - 8,
            float(row.get("timestamp_end", 0)) + 8,
            row.get("asset_id", ""),
        ):
            candidate = event.get("evidence_id", "")
            if candidate and candidate != evidence_id:
                candidates.setdefault(
                    candidate,
                    {"evidence_id": candidate, "reason": "temporal_adjacent", "score": 0.6},
                )
        ordered = sorted(candidates.values(), key=lambda c: (-c["score"], c["evidence_id"]))
        selected = ordered[:budget]
        for item in selected:
            self.store.update(
                "evidence_units", "evidence_id", item["evidence_id"],
                metadata_json={
                    **(self.store.get("evidence_units", "evidence_id", item["evidence_id"]).get("metadata", {})),
                    "speculative": True, "prefetch_reason": item["reason"],
                    "prefetched_at": utc_now(),
                },
            )
            self.stats["scheduled"] += 1
        return selected

    def max_prefetch(self) -> int:
        return max(1, self.settings.max_prefetch_pages)

    def mark_used(self, evidence_id: str) -> None:
        self.stats["used"] += 1
        self.store.update(
            "evidence_units", "evidence_id", evidence_id,
            metadata_json={
                **self.store.get("evidence_units", "evidence_id", evidence_id).get("metadata", {}),
                "speculative": False, "used": True,
            },
        )

    def cancel(self, evidence_ids: list[str]) -> int:
        count = 0
        for evidence_id in evidence_ids:
            row = self.store.get("evidence_units", "evidence_id", evidence_id)
            if row and row.get("metadata", {}).get("speculative"):
                self.store.update(
                    "evidence_units", "evidence_id", evidence_id,
                    metadata_json={**row["metadata"], "speculative": False,
                                   "cancelled": True},
                )
                self.stats["wasted"] += 1
                count += 1
        return count
