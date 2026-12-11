from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.api.routes import create_app
from app.evaluation.integrity_benchmark import run_all_integrity_benchmarks
from app.system import CognitiveMMUSystem


def test_integrity_api(system: CognitiveMMUSystem) -> None:
    client = TestClient(create_app(system))
    assert client.get("/integrity/status").status_code == 200
    created = client.post(
        "/integrity/memories",
        json={
            "memory_id": "API_M1", "content_preview": "JWT expiry configured",
            "source_id": "DOC_API", "confidence": 0.8,
        },
    )
    assert created.status_code == 200
    assert client.post(
        "/integrity/evidence",
        json={
            "evidence_id": "API_E1", "memory_id": "API_M1",
            "content_preview": "JWT expiry configured", "source_id": "DOC_API",
            "trust_level": "SOURCE_VERIFIED",
        },
    ).status_code == 200
    verified = client.post(
        "/integrity/verify", json={"memory_id": "API_M1"}
    ).json()
    assert verified["status"] == "VERIFIED"
    inspected = client.get("/integrity/inspect/API_M1").json()
    assert inspected["verification_runs"]
    assert client.post(
        "/integrity/retrieve", json={"query": "JWT", "policy": "strict"}
    ).json()["results"]
    drift = client.post(
        "/integrity/drift",
        json={"memory_id": "API_M1", "new_claim": "JWT expiry not required"},
    ).json()
    assert drift["detected"] is True
    assert client.post(
        "/integrity/quarantine",
        json={"memory_id": "API_M1", "reason": "test quarantine"},
    ).json()["quarantined"] is True
    assert client.post(
        "/integrity/restore", json={"memory_id": "API_M1", "state": "PARTIALLY_VERIFIED"}
    ).json()["restored"] is True
    assert client.get("/integrity/events").json()["events"]
    assert client.post("/integrity/revalidate?memory_id=API_M1").status_code == 200
    assert client.post("/integrity/process-due").status_code == 200


def test_integrity_benchmark_is_measured() -> None:
    result = run_all_integrity_benchmarks()
    json.dumps(result)
    modes = {s["mode"] for s in result["scenarios"]}
    assert modes == {"standard_semantic", "governed_provenance", "trust_aware"}
    trust = next(s for s in result["scenarios"] if s["mode"] == "trust_aware")
    assert trust["retrieval_precision"] == 1.0
    assert trust["false_acceptance_rate"] == 0.0
    assert trust["outdated_detected"] is True
    assert trust["contradiction_detected"] is True
    assert len(result["ablations"]) == 4
    assert "report_markdown" in result
