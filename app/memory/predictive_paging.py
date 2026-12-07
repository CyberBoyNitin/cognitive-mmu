"""Predictive page-fault engine (v0.2).

Produces explainable, bounded heuristics about which pages may be needed next.
The prediction score is a weighted ranking score, NOT a calibrated probability.
Missing signals are recorded as missing and contribute no weight.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable
from uuid import uuid4

from ..core.config import Settings
from .page import utc_now
from .page_store import PageStore
from .task_planner import TaskRepresentation

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]*|\d+")


@dataclass
class Prediction:
    prediction_id: str
    session_id: str
    task_id: str
    page_id: str
    prediction_score: float
    confidence: float
    contributing_signals: dict[str, float] = field(default_factory=dict)
    missing_signals: list[str] = field(default_factory=list)
    reason: str = ""
    predicted_subgoal: str = ""
    prediction_timestamp: str = field(default_factory=utc_now)
    outcome: str = "pending"

    def to_dict(self) -> dict[str, Any]:
        return {
            "prediction_id": self.prediction_id,
            "session_id": self.session_id,
            "task_id": self.task_id,
            "page_id": self.page_id,
            "prediction_score": round(self.prediction_score, 6),
            "confidence": round(self.confidence, 6),
            "contributing_signals": {
                k: round(v, 6) for k, v in self.contributing_signals.items()
            },
            "missing_signals": self.missing_signals,
            "reason": self.reason,
            "predicted_subgoal": self.predicted_subgoal,
            "prediction_timestamp": self.prediction_timestamp,
            "outcome": self.outcome,
            "calibrated_probability": False,
        }


def _normalize(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    highest = max(scores.values())
    if highest <= 0:
        return {key: 0.0 for key in scores}
    return {key: value / highest for key, value in scores.items()}


def _age_seconds(timestamp: str) -> float:
    try:
        parsed = datetime.fromisoformat(timestamp)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return max(0.0, time.time() - parsed.timestamp())
    except (ValueError, TypeError):
        return float("inf")


class PredictivePagingEngine:
    def __init__(
        self,
        store: PageStore,
        settings: Settings | None = None,
        retriever: Any = None,
        page_graph: Any = None,
        learning: Any = None,
    ) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.retriever = retriever
        self.page_graph = page_graph
        self.learning = learning

    @staticmethod
    def _keywords(text: str) -> set[str]:
        return {t.lower() for t in _TOKEN_RE.findall(text) if len(t) > 2}

    def _retrieve(self, query: str, top_k: int) -> dict[str, float]:
        if not query.strip():
            return {}
        results = []
        try:
            if self.retriever is not None and hasattr(self.retriever, "hybrid_search"):
                results = self.retriever.hybrid_search(query, top_k=top_k, use_graph=False)
            elif self.retriever is not None:
                results = self.retriever.search_pages(query, top_k=top_k)
        except Exception:
            results = []
        return {r.page_id: float(r.score) for r in results if float(r.score) > 0}

    def predict_next_pages(
        self,
        task: TaskRepresentation,
        active_page_ids: Iterable[str] | None = None,
        session_id: str = "",
        top_k: int | None = None,
        search_queries: list[str] | None = None,
    ) -> list[Prediction]:
        """Rank likely-next pages using all available, normalized signals."""
        active = set(active_page_ids or set())
        budget = top_k or self.settings.prediction_top_k
        queries = [task.raw_task, *(sg.text for sg in task.subgoals), *(search_queries or [])]

        task_scores: dict[str, float] = {}
        subgoal_scores: dict[str, float] = {}
        subgoal_owner: dict[str, str] = {}
        intent_scores: dict[str, float] = {}
        for query in queries:
            ranked = self._retrieve(query, self.settings.prediction_top_k)
            if not ranked:
                continue
            norm = _normalize(ranked)
            if query == task.raw_task:
                for pid, value in norm.items():
                    task_scores[pid] = max(task_scores.get(pid, 0.0), value)
            elif query in (search_queries or []):
                for pid, value in norm.items():
                    intent_scores[pid] = max(intent_scores.get(pid, 0.0), value)
            else:
                for pid, value in norm.items():
                    if value > subgoal_scores.get(pid, 0.0):
                        subgoal_scores[pid] = value
                        subgoal_owner[pid] = query

        graph_scores: dict[str, float] = {}
        if self.settings.enable_page_graph and self.page_graph is not None:
            for active_id in active:
                for edge in self.page_graph.get_related_pages(active_id, min_score=0.1):
                    pid = edge.target_page_id
                    graph_scores[pid] = max(graph_scores.get(pid, 0.0), edge.score)
        graph_scores = _normalize(graph_scores)

        recent_scores: dict[str, float] = {}
        for pid in set(task_scores) | set(subgoal_scores) | set(intent_scores) | set(graph_scores):
            rows = self.store.list_access_history(page_id=pid, limit=3)
            if not rows:
                continue
            newest = max(_age_seconds(r["timestamp"]) for r in rows)
            if math.isfinite(newest):
                recent_scores[pid] = math.exp(
                    -newest / max(1.0, self.settings.recency_tau_seconds)
                )

        candidates = set(task_scores) | set(subgoal_scores) | set(intent_scores) | set(graph_scores)
        candidates -= active
        weights = {
            "task": self.settings.prediction_w_task,
            "subgoal": self.settings.prediction_w_subgoal,
            "graph": self.settings.prediction_w_graph,
            "coaccess": self.settings.prediction_w_coaccess,
            "recent": self.settings.prediction_w_recent,
            "intent": self.settings.prediction_w_intent,
        }
        predictions: list[Prediction] = []
        for pid in sorted(candidates):
            values = {
                "task": task_scores.get(pid),
                "subgoal": subgoal_scores.get(pid),
                "graph": graph_scores.get(pid),
                "coaccess": (
                    self.learning.get_coaccess_probability(sorted(active), pid)
                    if self.learning is not None else None
                ),
                "recent": recent_scores.get(pid),
                "intent": intent_scores.get(pid) if search_queries else None,
            }
            present = {k: v for k, v in values.items() if v is not None}
            missing = [k for k, v in values.items() if v is None]
            denominator = sum(weights[k] for k in present)
            score = (
                sum(weights[k] * v for k, v in present.items()) / denominator
                if denominator > 0 else 0.0
            )
            strongest = sorted(present.items(), key=lambda item: (-item[1], item[0]))[:3]
            reason = "signals: " + ", ".join(f"{k}={v:.2f}" for k, v in strongest)
            confidence = min(1.0, score * (0.6 + 0.08 * len(present)))
            prediction = Prediction(
                prediction_id=f"PRD_{uuid4().hex[:10]}",
                session_id=session_id,
                task_id=task.task_id,
                page_id=pid,
                prediction_score=score,
                confidence=confidence,
                contributing_signals=present,
                missing_signals=missing,
                reason=reason,
                predicted_subgoal=subgoal_owner.get(pid, ""),
            )
            predictions.append(prediction)
            if self.learning is not None:
                self.learning.record_prediction(prediction)
        predictions.sort(key=lambda p: (-p.prediction_score, p.page_id))
        return predictions[:budget]

    def cancel_stale(self, task_id: str) -> int:
        rows = self.store.list_predictions(task_id=task_id, limit=1000)
        count = 0
        for row in rows:
            if row["outcome"] == "pending":
                self.store.update_prediction_outcome(row["id"], "cancelled")
                count += 1
        return count

    def expire_old_predictions(self, task_id: str | None = None) -> int:
        rows = self.store.list_predictions(task_id=task_id, limit=1000)
        count = 0
        for row in rows:
            if row["outcome"] != "pending":
                continue
            if _age_seconds(row["created_at"]) > self.settings.prediction_ttl_seconds:
                self.store.update_prediction_outcome(row["id"], "expired")
                count += 1
        return count

    def get_predictions(self, task_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        return self.store.list_predictions(task_id=task_id, limit=limit)
