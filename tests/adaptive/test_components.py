from __future__ import annotations

from dataclasses import replace

import pytest

from app.adaptive.cache_policy import CacheCandidate, CachePolicyEngine
from app.adaptive.controller import AdaptiveMemoryController
from app.adaptive.experiments import ExperimentEngine
from app.adaptive.scheduler import ResourceRequest
from app.adaptive.telemetry import TelemetryEngine
from app.core.config import Settings
from app.memory_lifecycle.store import LifecycleStore


@pytest.fixture
def adaptive(tmp_path):
    settings = replace(Settings(), db_path=tmp_path / "adaptive.db")
    store = LifecycleStore(settings.db_path)
    controller = AdaptiveMemoryController(store, settings)
    controller.bind("SESSION_1", "TASK_1")
    try:
        yield controller, store, settings
    finally:
        store.close()


def test_telemetry_records_and_sanitizes(adaptive) -> None:
    controller, _, _ = adaptive
    event = controller.telemetry.emit(
        "PAGE_ACCESSED", memory_id="PAGE_000001", latency_ms=2.5,
        text="sensitive payload", password="secret",
    )
    assert event["event_id"].startswith("TEL_")
    assert "text" not in event["payload_json"] and "password" not in event["payload_json"]
    assert controller.telemetry.stats()["total"] == 1
    assert controller.telemetry.query(operation="PAGE_ACCESSED")


def test_utility_score_is_explainable(adaptive) -> None:
    controller, _, _ = adaptive
    score = controller.score(
        "MEMORY_1",
        {
            "access_popularity": 0.9, "semantic_relevance": 0.8,
            "task_contribution": 0.7, "evidence_reliability": 1.0,
            "resource_efficiency": 0.5,
        },
    )
    assert 0 <= score["value"] <= 1
    assert set(score["components"]) == {
        "access_popularity", "semantic_relevance", "task_contribution",
        "evidence_reliability", "resource_efficiency",
    }
    assert score["reasons"]


def test_retrieval_optimizer_adapts_from_measurements(adaptive) -> None:
    controller, _, _ = adaptive
    assert controller.select_retrieval("initial query") == "hybrid"
    for _ in range(5):
        controller.retrieval.record("bm25", True, 1.0, 1.0)
    assert controller.retrieval.select("any query") == "bm25"
    stats = controller.retrieval.statistics()
    assert stats["strategies"]["bm25"]["hit_rate"] == 1.0


def test_predictive_optimizer_tracks_useful_and_wasted(adaptive) -> None:
    controller, _, _ = adaptive
    for useful in (True, True, False):
        controller.predictive.record("rule", useful, 3.0)
    stats = controller.predictive.statistics()["policies"]["rule"]
    assert stats["useful_ratio"] == pytest.approx(2 / 3, abs=0.01)
    assert stats["wasted_ratio"] == pytest.approx(1 / 3, abs=0.01)
    assert 0.3 <= stats["threshold"] <= 0.95


def test_cache_policies_are_comparable_and_protect_pinned(adaptive) -> None:
    controller, _, _ = adaptive
    candidates = [
        CacheCandidate("C1", 1.0, 2, 1024, pinned=True),
        CacheCandidate("C2", 2.0, 1, 2048, in_flight=True),
        CacheCandidate("C3", 3.0, 4, 4096),
    ]
    for policy in ("lru", "lfu", "cost_aware", "task_aware", "hybrid"):
        result = controller.cache.evaluate([[Candidate for Candidate in candidates]], policy)
        assert result["protected_violations"] == 0
        assert result["evictions"] == 1


def test_scheduler_enforces_concurrency_and_budget(adaptive) -> None:
    controller, _, settings = adaptive
    for index in range(settings.max_concurrent_sessions):
        plan = controller.schedule(task_id=f"T{index}", bytes_required=1000)
        assert plan["admit"]
    rejected = controller.schedule(task_id="overflow", bytes_required=1000)
    assert not rejected["admit"] and "concurrency_limit" in rejected["reasons"]
    oversized = controller.schedule(task_id="big", bytes_required=settings.cpu_memory_budget_bytes + 1)
    assert not oversized["admit"] and "cpu_memory_budget" in oversized["reasons"]


def test_feedback_cycle_versions_and_rollback(adaptive) -> None:
    controller, _, _ = adaptive
    first = controller.feedback_cycle(
        success=True, latency_ms=10.0, retrieval_strategy="hybrid",
        retrieval_success=True, retrieval_latency_ms=2.0, prefetch_useful=True,
    )
    explanation = controller.explain(first["decision_id"])
    assert "Decision:" in explanation and "Policy:" in explanation
    version = first["policy_version"]
    assert controller.status()["current_policy"] == version
    second = controller.feedback_cycle(success=False, latency_ms=20.0)
    assert second["policy_version"] != version
    assert controller.rollback(version)
    assert controller.feedback.policies.current("adaptive")["rollback_of"] == version


def test_experiments_are_reproducible(adaptive) -> None:
    controller, store, _ = adaptive
    engine = ExperimentEngine(store, controller.settings)
    a = engine.compare_policies(["lru", "hybrid"], seed=3, trials=2)
    b = engine.compare_policies(["lru", "hybrid"], seed=3, trials=2)
    assert a["results"] == b["results"]
    assert a["experiment_id"] != b["experiment_id"]
    assert engine.list_experiments()
