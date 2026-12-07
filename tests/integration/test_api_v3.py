from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from app.api.routes import create_app
from app.system import CognitiveMMUSystem


def test_kv_api_endpoints(system: CognitiveMMUSystem) -> None:
    kv = system.kv
    assert kv is not None
    client = TestClient(create_app(system))
    execution = asyncio.run(
        system.cache_runner.prepare(
            [
                {"role": "system", "content": "System."},
                {"role": "user", "content": "Investigate KV cache API."},
            ],
            [], "API_SESSION", "API_TASK",
        )
    )
    address = execution.cache_address

    assert client.get("/kv/status").status_code == 200
    caps = client.get("/kv/capabilities").json()
    assert "runtime" in caps["capabilities"]
    assert any(o["cache_address"] == address for o in client.get("/kv/cache").json()["objects"])
    assert client.get(f"/kv/cache/{address}").status_code == 200
    manifest = client.get(f"/kv/cache/{address}/manifest").json()
    assert manifest["model_id"]
    assert client.post(f"/kv/cache/{address}/validate").json()["valid"] is True
    offload = client.post(f"/kv/cache/{address}/offload?tier=cpu").json()
    assert offload["status"] == "completed"
    restore = client.post(f"/kv/cache/{address}/restore?tier=gpu").json()
    assert restore["status"] == "completed"
    assert "transfers" in client.get("/kv/transfers").json()
    assert "cache" in client.get("/kv/statistics").json()
    assert client.get("/kv/events").json()["events"]
    assert client.post(f"/kv/cache/{address}/invalidate").json()["invalidated"] is True


def test_cli_kv_status(system: CognitiveMMUSystem, capsys) -> None:
    from app.main import cmd_kv

    assert cmd_kv(system, "status", None, "cpu") == 0
    output = capsys.readouterr().out
    assert "EXECUTION MEMORY" in output
