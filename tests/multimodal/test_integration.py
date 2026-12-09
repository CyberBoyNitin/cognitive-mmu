from __future__ import annotations

import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app.api.routes import create_app
from app.core.config import Settings
from app.evaluation.multimodal_benchmark import run_all_multimodal_benchmarks
from app.memory_lifecycle.store import LifecycleStore
from app.multimodal.controller import MultimodalController
from app.multimodal.evidence_fusion import EvidenceFusion
from app.system import CognitiveMMUSystem


def test_grounded_answer_separates_evidence_roles() -> None:
    from app.evaluation.multimodal_benchmark import _pdf, _png, _video, _wav
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        settings = replace(
            Settings(), db_path=Path(tmp) / "m.db", media_storage_path=Path(tmp) / "media"
        )
        store = LifecycleStore(settings.db_path)
        controller = MultimodalController(store, settings)
        try:
            controller.bind_session("S", "T")
            controller.ingest(_pdf("Product uses firmware 7"), "spec.pdf")
            controller.ingest(_png((1, 2, 3)), "product.png")
            controller.ingest(_wav(), "notes.wav", duration_hint=2.0)
            controller.ingest(_video(), "device.mp4", duration_hint=16.0)
            answer = controller.grounded_answer("What changed about the product?")
            roles = answer["evidence_report"]["roles"]
            assert not answer["evidence_report"]["abstain"]
            assert "DIRECT_OBSERVATION" in roles
            assert "UNVERIFIED_DESCRIPTION" in roles
            assert set(roles) <= {
                "DIRECT_OBSERVATION", "TRANSCRIBED_CONTENT", "DOCUMENT_ASSERTION",
                "MODEL_INFERENCE", "USER_ASSERTION", "UNVERIFIED_DESCRIPTION",
            }
            assert "Firmware" not in answer["answer"] or "DOCUMENT_ASSERTION" in roles
            report = EvidenceFusion(settings).build_report("q", [])
            assert report["abstain"] is True
        finally:
            store.close()


def test_context_compiler_respects_budget() -> None:
    from app.multimodal.cross_modal_retrieval import MultimodalResult

    settings = replace(Settings(), max_l1_tokens=400)
    controller = MultimodalController.__new__(MultimodalController)
    from app.core.tokenizer import Tokenizer
    from app.multimodal.context_compiler import MultimodalContextCompiler

    compiler = MultimodalContextCompiler(Tokenizer(settings.tokenizer_backend), settings)
    results = [
        MultimodalResult(
            evidence_id=f"EVD_{i:06d}", asset_id="AST_000001", modality="image",
            representation_type="IMAGE_DESCRIPTION", content="x" * 300,
            score=1.0, method="lexical", reason="test", signals={}, source_hash="abc",
            timestamp_start=0.0, timestamp_end=1.0, access_scope="session",
        )
        for i in range(10)
    ]
    compiled = compiler.compile("question", results, budget=400, output_reserve=100)
    assert compiled["tokens"] <= 400
    assert compiled["included_evidence"]


def test_multimodal_api(system: CognitiveMMUSystem) -> None:
    client = TestClient(create_app(system))
    assert client.get("/multimodal/capabilities").status_code == 200
    stats = client.get("/multimodal/statistics").json()
    assert "assets" in stats and "evidence" in stats
    upload = client.post(
        "/multimodal/ingest",
        files={"file": ("api.png", b"\x89PNG\r\n\x1a\n" + b"x" * 32, "image/png")},
    )
    assert upload.status_code == 200
    asset_id = upload.json()["asset"]["asset_id"]
    assert "storage_location" not in upload.json()["asset"]
    assert client.get("/multimodal/assets").status_code == 200
    assert client.get(f"/multimodal/assets/{asset_id}").status_code == 200
    evidence_id = upload.json()["evidence_units"][0]["evidence_id"]
    assert client.get(f"/multimodal/evidence/{evidence_id}").status_code == 200
    assert client.get(f"/multimodal/evidence/{evidence_id}/lineage").status_code == 200
    search = client.post(
        "/multimodal/search/cross-modal", json={"query": "api image", "top_k": 5}
    )
    assert search.status_code == 200
    assert client.get(f"/multimodal/timeline/{asset_id}").status_code == 200
    assert client.get("/multimodal/events").status_code == 200


def test_vertical_slice_benchmark_has_real_evidence() -> None:
    result = run_all_multimodal_benchmarks(Settings())
    json.dumps(result)
    names = {s["scenario"] for s in result["scenarios"]}
    assert names == {"vertical_slice", "D_cross_modal_retrieval", "F_modality_ablation"}
    slice_ = result["scenarios"][0]
    assert slice_["assets"] == 5
    assert slice_["evidence_units"] > 10
    assert slice_["originals_recoverable"] is True
    assert slice_["direct_observation_present"] is True
    assert slice_["answer_abstained"] is False
