"""Adaptive Memory Controller — v0.7 central coordinator."""
from __future__ import annotations

from typing import Any

from ..core.config import Settings
from ..memory_lifecycle.store import LifecycleStore
from .cache_policy import CacheCandidate, CachePolicyEngine
from .decisions import DecisionInspector
from .feedback import FeedbackLoop
from .predictive_optimizer import PredictiveOptimizer
from .retrieval_optimizer import RetrievalOptimizer
from .scheduler import ResourceAwareScheduler, ResourceRequest
from .telemetry import TelemetryEngine
from .utility import UtilityScoringEngine


class AdaptiveMemoryController:
    """Coordinates telemetry, scoring, learning and bounded decisions."""

    def __init__(
        self,
        store: LifecycleStore,
        settings: Settings | None = None,
        semantic_manager: Any = None,
        cognitive: Any = None,
        kv: Any = None,
        multimodal: Any = None,
    ) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.semantic_manager = semantic_manager
        self.cognitive = cognitive
        self.kv = kv
        self.multimodal = multimodal
        self.session_id = ""
        self.task_id = ""

        self.telemetry = TelemetryEngine(store, self.settings)
        self.utility = UtilityScoringEngine(self.settings)
        self.retrieval = RetrievalOptimizer(store, self.settings)
        self.predictive = PredictiveOptimizer(store, self.settings)
        self.cache = CachePolicyEngine(store, self.settings)
        self.scheduler = ResourceAwareScheduler(store, self.settings)
        self.decisions = DecisionInspector(store, self.settings)
        self.feedback = FeedbackLoop(
            store, self.telemetry, self.retrieval, self.predictive,
            self.cache, self.scheduler, self.decisions, self.settings,
        )

    def bind(self, session_id: str, task_id: str) -> None:
        self.session_id = session_id
        self.task_id = task_id
        self.telemetry.bind(session_id, task_id)
        self.decisions.bind(session_id, task_id)

    def score(self, memory_id: str, signals: dict[str, float]) -> dict[str, Any]:
        return self.utility.score(memory_id, signals).to_dict()

    def select_retrieval(self, query: str, **context: Any) -> str:
        selected = self.retrieval.select(query, context)
        decision_id = self.decisions.record(
            action=f"RETRIEVE_WITH:{selected}",
            reason="measured strategy hit rate and latency",
            alternatives=list(self.retrieval._stats.keys()),
            estimated_cost=0.0, expected_benefit=1.0, confidence=0.5,
            policy_version=self.current_policy(),
        )
        self.telemetry.emit(
            "PAGE_RETRIEVED", memory_id=query[:80], outcome=selected,
            policy_version=self.current_policy(), decision_id=decision_id,
        )
        return selected

    def select_prediction_policy(self, **context: Any) -> str:
        return self.predictive.select_policy(context)

    def schedule(self, **kwargs: Any) -> dict[str, Any]:
        request = ResourceRequest(task_id=kwargs.get("task_id", self.task_id), **{
            k: v for k, v in kwargs.items() if k != "task_id"
        })
        decision = self.scheduler.plan(request)
        self.decisions.record(
            action="SCHEDULE_RESOURCES",
            reason=";".join(decision.get("reasons", [])),
            alternatives=["reject", "defer"],
            estimated_cost=request.bytes_required / 1e6,
            expected_benefit=decision.get("retrieval_depth", 0),
            confidence=1.0, policy_version=self.current_policy(),
        )
        return decision

    def select_victim(self, candidates: list[CacheCandidate]) -> dict[str, Any] | None:
        victim = self.cache.select_victim(candidates)
        if victim is None:
            return None
        self.telemetry.emit(
            "PAGE_EVICTED", memory_id=victim.cache_id,
            resource_bytes=victim.byte_size, outcome=self.cache.active,
        )
        return {"cache_id": victim.cache_id, "policy": self.cache.active}

    def feedback_cycle(self, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("task_id", self.task_id)
        return self.feedback.cycle(**kwargs)

    def current_policy(self) -> str:
        current = self.feedback.policies.current("adaptive")
        return current["version"] if current else "v0.7-baseline"

    def rollback(self, version: str) -> bool:
        ok = self.feedback.rollback(version)
        if ok:
            self.decisions.record(
                action="POLICY_ROLLBACK", reason=f"rolled back to {version}",
                alternatives=[], confidence=1.0, policy_version=self.current_policy(),
            )
        return ok

    def explain(self, decision_id: str) -> str:
        return self.decisions.explain(decision_id)

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.settings.enable_adaptive_optimization,
            "session_id": self.session_id,
            "task_id": self.task_id,
            "current_policy": self.current_policy(),
            "feedback": self.feedback.statistics(),
            "utility_weights": dict(self.utility.weights),
            "decisions": len(self.decisions.list()),
        }

    def format_status(self) -> str:
        status = self.status()
        feedback = status["feedback"]
        return "\n".join(
            [
                "COGNITIVE MMU v0.7 — ADAPTIVE MEMORY",
                f"  Enabled: {status['enabled']}",
                f"  Active policy: {status['current_policy']}",
                f"  Feedback cycles: {feedback['cycles']}",
                f"  Telemetry events: {feedback['telemetry']['total']}",
                f"  Cache hit rate: {feedback['telemetry'].get('by_operation', {}).get('CACHE_HIT', 0)}",
                f"  Decisions recorded: {status['decisions']}",
                f"  Scheduler: {feedback['scheduler']['decisions']} plans",
            ]
        )
