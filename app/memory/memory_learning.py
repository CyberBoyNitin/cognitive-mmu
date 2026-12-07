"""Statistical memory learning (no LLM training or fine-tuning).

Learns from observed page accesses, predictions, and prefetch outcomes. A page
is never declared useless merely because one session did not touch it.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from ..core.config import Settings
from .page import utc_now
from .page_store import PageStore


class MemoryLearningEngine:
    def __init__(self, store: PageStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.session_accesses: dict[str, list[str]] = defaultdict(list)
        self.session_predictions: dict[str, int] = defaultdict(int)
        self.session_prefetches: dict[str, int] = defaultdict(int)

    def record_page_access(
        self, page_id: str, session_id: str, task_id: str, event_type: str = "access"
    ) -> None:
        self.store.add_access(session_id, task_id, page_id, event_type, utc_now())
        self.store.bump_counter("page_accesses")
        self.session_accesses[f"{session_id}:{task_id}"].append(page_id)

    def record_prediction(self, prediction: Any) -> None:
        payload = prediction.to_dict() if hasattr(prediction, "to_dict") else dict(prediction)
        self.store.add_prediction(payload)
        self.store.bump_counter("predictions")
        task_id = payload.get("task_id", "")
        self.session_predictions[task_id] += 1

    def mark_prediction_outcome(self, prediction_id: str, outcome: str) -> None:
        self.store.update_prediction_outcome(prediction_id, outcome)

    def record_prefetch_outcome(
        self,
        page_id: str,
        session_id: str,
        task_id: str,
        status: str,
        used: bool = False,
        latency_ms: float = 0.0,
        time_to_use_ms: float = 0.0,
    ) -> dict[str, Any]:
        outcome = {
            "page_id": page_id,
            "session_id": session_id,
            "task_id": task_id,
            "status": status,
            "used": used,
            "wasted": status in {"completed", "loaded"} and not used,
            "latency_ms": latency_ms,
            "time_to_use_ms": time_to_use_ms,
            "created_at": utc_now(),
        }
        self.store.add_prefetch_outcome(outcome)
        self.store.bump_counter("prefetch_" + status)
        if used:
            self.store.bump_counter("prefetch_used")
        self.session_prefetches[task_id] += 1
        return outcome

    def update_coaccess_statistics(self, page_ids: list[str], session_id: str = "") -> None:
        if not self.settings.enable_coaccess_learning:
            return
        unique = [pid for pid in dict.fromkeys(page_ids) if pid]
        for i in range(len(unique)):
            for j in range(i + 1, len(unique)):
                self.store.bump_coaccess(unique[i], unique[j], utc_now())

    def get_coaccess_probability(
        self, active_page_ids: list[str] | set[str], candidate_id: str
    ) -> float | None:
        """Empirical co-access frequency, or None when evidence is insufficient."""
        if not self.settings.enable_coaccess_learning or not active_page_ids:
            return None
        rows = self.store.list_coaccess(min_count=self.settings.coaccess_min_observations)
        counts = []
        for row in rows:
            pair = {row["page_a"], row["page_b"]}
            if candidate_id in pair and pair & set(active_page_ids):
                counts.append(int(row["count"]))
        if not counts:
            return None
        total = sum(int(r["count"]) for r in rows) or 1
        return min(1.0, sum(counts) / total)

    def calculate_page_utility(self, page_id: str) -> float:
        """Heuristic utility in [0, 1] derived from observed evidence only."""
        page = self.store.get_page(page_id)
        if page is None:
            return 0.0
        accesses = int(page.access_count)
        access_component = min(1.0, accesses / 5.0)
        predictions = [
            p for p in self.store.list_predictions(limit=1000) if p["page_id"] == page_id
        ]
        successful = sum(1 for p in predictions if p["outcome"] == "used")
        prediction_component = (
            successful / len(predictions) if predictions else 0.0
        )
        derived = sum(
            1 for record in self.store.list_derived_memories(page_id)
        )
        derived_component = min(1.0, derived / 3.0)
        coaccess = self.store.list_coaccess(min_count=1)
        coaccess_count = sum(
            int(r["count"]) for r in coaccess if page_id in {r["page_a"], r["page_b"]}
        )
        coaccess_component = min(1.0, coaccess_count / 10.0)
        importance = float(page.metadata.get("importance", 0.5))
        return round(
            0.35 * access_component + 0.25 * prediction_component
            + 0.15 * derived_component + 0.15 * coaccess_component
            + 0.10 * max(0.0, min(1.0, importance)),
            6,
        )

    def get_learning_statistics(self) -> dict[str, Any]:
        outcomes = self.store.list_prefetch_outcomes(limit=2000)
        completed = [o for o in outcomes if o["status"] in {"completed", "loaded"}]
        used = [o for o in completed if o["used"]]
        predictions = self.store.list_predictions(limit=2000)
        decided = [p for p in predictions if p["outcome"] not in {"pending"}]
        successful = [p for p in decided if p["outcome"] == "used"]
        coaccess = self.store.list_coaccess(min_count=1)
        return {
            "page_accesses": self.store.get_counter("page_accesses"),
            "predictions_total": len(predictions),
            "predictions_used": len(successful),
            "prediction_success_rate": (
                len(successful) / len(decided) if decided else 0.0
            ),
            "prefetches_total": len(outcomes),
            "prefetches_completed": len(completed),
            "prefetches_used": len(used),
            "useful_prefetch_precision": len(used) / len(completed) if completed else 0.0,
            "coaccess_pairs": len(coaccess),
            "strong_coaccess_pairs": sum(
                1 for r in coaccess if r["count"] >= self.settings.coaccess_min_observations
            ),
            "session_accesses": sum(len(v) for v in self.session_accesses.values()),
        }

    def reset_learning(self) -> None:
        self.store.reset_learning()
        self.session_accesses.clear()
        self.session_predictions.clear()
        self.session_prefetches.clear()
