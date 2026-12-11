from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.api.routes import create_app
from app.evaluation.distributed_benchmark import run_all_distributed_benchmarks
from app.system import CognitiveMMUSystem


def test_distributed_api(system: CognitiveMMUSystem) -> None:
    client = TestClient(create_app(system))
    assert client.post(
        "/distributed/agents", json={"agent_id": "api_a", "role": "research"}
    ).status_code == 200
    assert client.post(
        "/distributed/agents", json={"agent_id": "api_b", "role": "testing"}
    ).status_code == 200
    assert client.post(
        "/distributed/namespaces",
        json={"namespace_id": "api_team", "owner_agent_id": "api_a", "scope": "team_shared"},
    ).status_code == 200
    published = client.post(
        "/distributed/memories",
        json={
            "namespace_id": "api_team", "owner_agent_id": "api_a",
            "content_reference": "api verified fact", "semantic_descriptor": "api fact",
            "confidence": 0.9,
        },
    )
    assert published.status_code == 200
    memory_id = published.json()["memory_id"]

    denied = client.post(
        "/distributed/operations",
        json={
            "operation": "REQUEST_MEMORY", "memory_id": memory_id,
            "source_agent_id": "api_b", "destination_scope": "api_team",
            "requester_agent_id": "api_b",
        },
    ).json()
    assert denied["allowed"] is False

    granted = client.post(
        "/distributed/permissions",
        json={
            "memory_id": memory_id, "agent_id": "api_b",
            "permission": "read", "granted_by": "api_a",
        },
    ).json()
    assert granted["granted"] is True
    allowed = client.post(
        "/distributed/operations",
        json={
            "operation": "REQUEST_MEMORY", "memory_id": memory_id,
            "source_agent_id": "api_b", "destination_scope": "api_team",
            "requester_agent_id": "api_b",
        },
    ).json()
    assert allowed["allowed"] is True

    search = client.post(
        "/distributed/search", json={"query": "api fact", "agent_id": "api_b"}
    ).json()
    assert any(r["memory_id"] == memory_id for r in search["results"])
    assert client.get("/distributed/status").status_code == 200
    assert client.get(f"/distributed/inspect/{memory_id}").json()["memory"]["version"] == 1
    assert client.get("/distributed/conflicts").status_code == 200
    assert client.get("/distributed/events").json()["events"]
    sync = client.post(f"/distributed/sync/{memory_id}/api_b").json()
    assert sync["status"] == "COMPLETED"
    assert client.delete(f"/distributed/permissions/{memory_id}/api_b").json()["revoked"] >= 1


def test_distributed_benchmarks_are_reproducible() -> None:
    result = run_all_distributed_benchmarks()
    json.dumps(result)
    assert {s["mode"] for s in result["scenarios"]} == {
        "local_only", "shared_no_coordination", "coordinated"
    }
    coordinated = next(s for s in result["scenarios"] if s["mode"] == "coordinated")
    assert coordinated["retrieved"] is True
    assert coordinated["unauthorized_prevented"] is True
    assert coordinated["conflict_category"] is not None
    assert coordinated["resolution"] in {"PRESERVED_BOTH"} or coordinated["resolution"].startswith("WINNER:")
    assert coordinated["sync_status"] == "COMPLETED"
    assert len(result["ablations"]) == 4
    assert "report_markdown" in result
