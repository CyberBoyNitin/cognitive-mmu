from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.api.routes import create_app
from app.runtime.benchmark import run_release_benchmark
from app.runtime.examples import EXAMPLES
from app.runtime.observability import UnifiedInspector
from app.runtime.reference_agent import MemoryAwareAgent
from app.system import CognitiveMMUSystem


def test_runtime_api(system: CognitiveMMUSystem) -> None:
    client = TestClient(create_app(system))
    status = client.get("/runtime/status").json()
    assert status["version"] == "1.0.0"
    created = client.post(
        "/runtime/memory",
        json={"content": "FastAPI backend", "namespace": "api", "descriptor": "backend"},
    )
    assert created.status_code == 200
    memory_id = created.json()["memory_id"]
    results = client.post(
        "/runtime/retrieve", json={"query": "backend", "namespace": "api"}
    ).json()["results"]
    assert results
    assert client.get(f"/runtime/inspect/{memory_id}").status_code == 200
    assert client.post(f"/runtime/verify?memory_id={memory_id}").status_code == 200
    assert client.get("/runtime/memory?namespace=api").status_code == 200
    assert client.post("/runtime/migrate").status_code == 200


def test_reference_agent_persists_across_sessions(tmp_path) -> None:
    (tmp_path / "module.py").write_text("class Service:\n    pass\n", encoding="utf-8")
    agent = MemoryAwareAgent(db_path=str(tmp_path / "agent.db"))
    first = agent.investigate(tmp_path, "coding-1")
    assert first["findings"]
    resumed = agent.resume("coding-1")
    assert resumed["reused_memories"]


def test_examples_are_executable() -> None:
    results = {name: example() for name, example in EXAMPLES.items()}
    assert set(results) == {
        "chatbot", "assistant", "coding_agent", "multi_agent", "documents"
    }
    assert all(isinstance(value, dict) for value in results.values())


def test_release_benchmark_is_measured() -> None:
    result = run_release_benchmark()
    json.dumps(result)
    modes = {s["mode"] for s in result["scenarios"]}
    assert modes == {"basic", "deterministic", "adaptive"}
    assert all(s["retrieval_accuracy"] == 1.0 for s in result["scenarios"])
    assert all(s["latency_ms"] >= 0 for s in result["scenarios"])
    assert "report_markdown" in result


def test_unified_inspector(system: CognitiveMMUSystem) -> None:
    from app.runtime.config import RuntimeConfig
    from app.runtime.sync import CognitiveRuntimeSync

    runtime = CognitiveRuntimeSync({
        "db_path": str(system.settings.db_path),
        "documents_dir": str(system.settings.documents_dir),
        "media_storage_path": str(system.settings.media_storage_path),
    })
    runtime.initialize()
    try:
        created = runtime.store("Inspected fact", namespace="inspect")
        inspector = UnifiedInspector(runtime.runtime)
        dashboard = inspector.dashboard()
        assert "pages" in dashboard and "verification" in dashboard
        assert "Inspected fact" not in str(dashboard)
        explanation = inspector.explain(created["memory_id"])
        assert created["memory_id"] in explanation
    finally:
        runtime.shutdown()
