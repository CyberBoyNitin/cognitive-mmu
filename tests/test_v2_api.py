from __future__ import annotations

from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app.api.routes import create_app
from app.core.config import Settings
from app.system import CognitiveMMUSystem

from conftest import long_text


def test_v2_api_endpoints(settings, system: CognitiveMMUSystem) -> None:
    page_id = system.manager.allocate_page(
        long_text(30, prefix="api_v2"), source_name="api_v2.txt"
    ).pages[0].page_id
    client = TestClient(create_app(system))

    predicted = client.post("/memory/predict", json={"task": "Explain api_v2 alpha"})
    assert predicted.status_code == 200
    assert "predictions" in predicted.json()
    assert predicted.json()["predictions"]

    fetched = client.post(f"/memory/prefetch/{page_id}")
    assert fetched.status_code == 200
    assert fetched.json()["status"] in {"loaded_l2", "already_present"}

    assert "queue" in client.get("/memory/prefetch/queue").json()
    assert "predictions" in client.get("/memory/predictions").json()
    graph = client.get(f"/memory/graph/{page_id}")
    assert graph.status_code == 200
    assert graph.json()["lineage"]["source_text_immutable"] is True
    assert "edges" in client.get("/memory/graph/statistics").json()
    assert "admitted" in client.get("/memory/cache/statistics").json()
    assert "predictions_total" in client.get("/memory/learning/statistics").json()
    assert "attention_available" in client.get("/memory/attention/capabilities").json()
    assert "events" in client.get("/memory/events").json()


def test_configuration_validation() -> None:
    with pytest.raises(ValueError):
        replace(Settings(), prefetch_mode="unknown")
    with pytest.raises(ValueError):
        replace(Settings(), prediction_threshold=1.5)
    with pytest.raises(ValueError):
        replace(Settings(), page_size=0)
    assert Settings().version == "1.0.0"
