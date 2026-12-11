from __future__ import annotations

import json
from fastapi.testclient import TestClient

from app.adaptive.experiments import ExperimentEngine
from app.api.routes import create_app
from app.evaluation.adaptive_benchmark import run_all_adaptive_benchmarks
from app.system import CognitiveMMUSystem


def test_adaptive_api(system: CognitiveMMUSystem) -> None:
    client = TestClient(create_app(system))
    status = client.get("/adaptive/status").json()
    assert "current_policy" in status and "feedback" in status
    strategy = client.post(
        "/adaptive/retrieval", json={"query": "jwt authentication", "top_k": 5}
    ).json()
    assert strategy["strategy"]
    score = client.post(
        "/adaptive/utility",
        json={"memory_id": "MEMORY_1", "signals": {"task_contribution": 0.9}},
    ).json()
    assert "components" in score and score["calibrated_probability"] is False
    feedback = client.post(
        "/adaptive/feedback",
        json={
            "task_id": "API_TASK", "success": True, "latency_ms": 4.0,
            "retrieval_strategy": "hybrid", "retrieval_success": True,
            "retrieval_latency_ms": 1.0, "prefetch_useful": True,
        },
    ).json()
    assert feedback["decision_id"]
    decision = client.get(f"/adaptive/decisions/{feedback['decision_id']}").json()
    assert "explanation" in decision
    telemetry = client.get("/adaptive/telemetry").json()
    assert telemetry["stats"]["total"] >= 1
    experiments = client.post(
        "/adaptive/experiments",
        json={"policies": ["lru", "hybrid"], "seed": 5, "trials": 1},
    ).json()
    assert experiments["results"]
    assert client.get("/adaptive/experiments").status_code == 200
    assert client.post(
        "/adaptive/rollback", json={"version": "does-not-exist"}
    ).json()["rolled_back"] is False


def test_benchmarks_and_ablation(system: CognitiveMMUSystem) -> None:
    result = run_all_adaptive_benchmarks(system.settings)
    json.dumps(result)
    names = {s["scenario"] for s in result["scenarios"]}
    assert names == {
        "A_retrieval_efficiency", "B_predictive_paging", "C_cache_management",
        "D_long_horizon", "E_resource_efficiency",
    }
    retrieval = result["scenarios"][0]
    assert retrieval["recall_at_3"] == 1.0
    cache = result["scenarios"][2]
    assert all(r["protected_violations"] == 0 for r in cache["results"])
    engine = ExperimentEngine(system.store, system.settings)
    ablation = engine.ablation(system.adaptive, ["adaptive_retrieval", "feedback_learning"])
    assert ablation["disabled"]
    assert "ablated_decision" in ablation
