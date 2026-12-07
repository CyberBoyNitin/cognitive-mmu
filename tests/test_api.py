from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.routes import create_app
from app.system import CognitiveMMUSystem

from conftest import long_text


def test_api_health_ingest_search_and_chat(system: CognitiveMMUSystem) -> None:
    client = TestClient(create_app(system))
    assert client.get("/health").json()["status"] == "ok"

    ingest = client.post(
        "/documents/ingest",
        json={"path": "sample.txt"},
    )
    # Path restriction is enforced against the configured documents directory.
    assert ingest.status_code in {400, 404}

    documents = system.settings.documents_dir
    documents.mkdir(parents=True, exist_ok=True)
    (documents / "sample.txt").write_text(long_text(40), encoding="utf-8")
    response = client.post("/documents/ingest", json={"path": "sample.txt"})
    assert response.status_code == 200
    page_id = response.json()["page_ids"][0]

    assert client.get("/documents").json()["count"] >= 1
    assert client.get("/memory/pages").json()["total"] >= 1
    assert client.get(f"/memory/page/{page_id}").json()["raw_text"]
    assert "l1" in client.get("/memory/state").json()
    results = client.post("/memory/search", json={"query": "alpha beta", "top_k": 3}).json()
    assert results["results"]

    fetched = client.post(f"/memory/fetch/{page_id}").json()
    assert fetched["status"] == "loaded"
    assert client.post(f"/memory/pin/{page_id}").json()["is_pinned"] is True
    assert client.post(f"/memory/unpin/{page_id}").json()["is_pinned"] is False

    chat = client.post("/chat", json={"task": "Describe the document."})
    assert chat.status_code == 200
    assert chat.json()["success"] is True
