from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.routes import create_app
from app.system import CognitiveMMUSystem


def test_cognitive_api_endpoints(system: CognitiveMMUSystem) -> None:
    client = TestClient(create_app(system))
    assert client.get("/cognitive/state").status_code == 200
    assert "governance" in client.get("/cognitive/health").json()
    event = client.post(
        "/cognitive/events",
        json={"event_type": "USER_MESSAGE", "content": "Project uses PostgreSQL"},
    )
    assert event.status_code == 200 and event.json()["event_id"]
    assert client.get("/memory/episodic").status_code == 200
    assert client.get("/memory/semantic").status_code == 200
    assert client.get("/memory/procedural").status_code == 200
    assert client.get("/memory/conflicts").status_code == 200
    snapshot = client.post("/memory/snapshots", json={"reason": "test"}).json()
    assert snapshot["snapshot_id"]
    assert client.post(f"/memory/snapshots/{snapshot['snapshot_id']}/restore").json()["restored"]
    session = client.post("/memory/sessions", json={"user_id": "u1"}).json()
    assert client.get(f"/memory/sessions/{session['session_id']}").status_code == 200
    assert "audit" in client.get("/memory/governance/audit").json()
    assert "events" in client.get("/memory/consolidation/history").json()
