from __future__ import annotations

from dataclasses import replace

import pytest

from app.core.config import Settings
from app.core.exceptions import CognitiveMMUError
from app.evaluation.multimodal_benchmark import _pdf, _png, _video, _wav
from app.memory_lifecycle.store import LifecycleStore
from app.multimodal.controller import MultimodalController
from app.multimodal.evidence import EvidenceUnit
from app.multimodal.security import MediaSecurity


@pytest.fixture
def mm(tmp_path):
    settings = replace(
        Settings(), db_path=tmp_path / "mm.db",
        documents_dir=tmp_path / "documents",
        media_storage_path=tmp_path / "media",
    )
    store = LifecycleStore(settings.db_path)
    controller = MultimodalController(store, settings)
    controller.bind_session("TEST_SESSION", "TEST_TASK")
    try:
        yield controller, store, settings
    finally:
        store.close()


def test_asset_registry_verify_dedup_and_delete(mm) -> None:
    controller, _, _ = mm
    data = _png((10, 20, 30))
    result = controller.ingest(data, "one.png")
    asset_id = result["asset"]["asset_id"]
    assert controller.assets.verify_asset(asset_id)
    duplicate = controller.ingest(data, "duplicate.png")
    assert duplicate["asset"]["asset_id"] == asset_id
    assert controller.assets.delete_asset(asset_id)
    assert not controller.assets.verify_asset(asset_id)
    assert controller.assets.get_asset(asset_id) is None


def test_image_evidence_and_original_reference(mm) -> None:
    controller, _, _ = mm
    result = controller.ingest(_png((200, 100, 50)), "photo.png")
    units = result["evidence_units"]
    assert any(u["representation_type"] == "ORIGINAL_MEDIA" for u in units)
    assert any(u["representation_type"] == "IMAGE_DESCRIPTION" for u in units)
    assert all(u["source_hash"] == result["asset"]["checksum"] for u in units)
    desc = next(u for u in units if u["representation_type"] == "IMAGE_DESCRIPTION")
    lineage = controller.lineage(desc["evidence_id"])
    assert lineage["evidence"]["parent_evidence_id"]
    assert controller.images.retrieve_image_evidence(desc["evidence_id"])["original_available"]


def test_audio_timestamped_segments(mm) -> None:
    controller, _, _ = mm
    result = controller.ingest(_wav(2.0), "clip.wav", duration_hint=2.0)
    asset_id = result["asset"]["asset_id"]
    segments = controller.audio.retrieve_audio_evidence(asset_id, 0.0, 1.0)
    assert segments
    assert all(s.timestamp_start >= 0 and s.timestamp_end > s.timestamp_start for s in segments)
    assert any(u["representation_type"] == "AUDIO_TRANSCRIPT" for u in result["evidence_units"])


def test_video_temporal_window_and_frames(mm) -> None:
    controller, _, _ = mm
    result = controller.ingest(_video(24.0), "repair.mp4", duration_hint=24.0)
    asset_id = result["asset"]["asset_id"]
    assert controller.video.sample_frames(asset_id)
    assert controller.video.detect_scenes(asset_id)
    window = controller.video.retrieve_video_segments(asset_id, 8.0, 16.0)
    assert window
    assert all(s.timestamp_start >= 0 for s in window)
    assert controller.video.search_video_by_time(12.0, window=4.0)


def test_document_pages_tables_and_figures(mm) -> None:
    controller, _, _ = mm
    result = controller.ingest(
        _pdf("Product uses Figure 2 and a table. | dev | value |"), "spec.pdf"
    )
    units = result["evidence_units"]
    assert any(u["document_page"] is not None for u in units)
    assert any(u["modality_fields"].get("figure_or_table") for u in units)
    assert any("|" in u["content_reference"] for u in units)


def test_cross_modal_graph_and_security(mm) -> None:
    controller, store, _ = mm
    asset = controller.ingest(_png((1, 2, 3)), "graph.png")["asset"]["asset_id"]
    unit = controller.allocator.list_evidence(asset)[0]
    controller.graph.add_cross_modal_relationship(
        "ProductX", unit.evidence_id, "DEPICTS", [unit.evidence_id],
        origin="model_suggestion", confidence=0.7,
    )
    neighbors = controller.graph.get_cross_modal_neighbors("ProductX")
    assert neighbors and neighbors[0]["verification_state"] == "UNVERIFIED"
    assert controller.graph.get_entity_evidence("ProductX") == [unit.evidence_id]
    security = MediaSecurity()
    with pytest.raises(CognitiveMMUError):
        security.validate_upload("bad.exe", b"MZ", "image")
    assert security.validate_remote_url("https://127.0.0.1/x") is False
    assert security.validate_remote_url("https://example.com/x") is False
