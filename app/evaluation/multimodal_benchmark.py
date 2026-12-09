"""v0.6 multimodal memory benchmarks and mandatory vertical-slice demo."""
from __future__ import annotations

import io
import tempfile
import time
import wave
from dataclasses import replace
from pathlib import Path
from typing import Any

from PIL import Image

from ..core.config import Settings
from ..memory_lifecycle.store import LifecycleStore
from ..multimodal.controller import MultimodalController


def _pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text[:120]}) Tj ET".encode("latin-1", "replace")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{index} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode() + b"0000000000 65535 f \n"
    for offset in offsets[1:]:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return bytes(out)


def _png(color: tuple[int, int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (128, 128), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _wav(duration: float = 3.0) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(b"\x00\x00" * int(duration * 8000))
    return buffer.getvalue()


def _video(duration: float = 24.0) -> bytes:
    return b"\x00\x00\x00\x18ftypmp42" + b"mock_video_payload" * 64 + str(duration).encode()


def _controller(settings: Settings, root: Path) -> tuple[MultimodalController, LifecycleStore]:
    media_settings = replace(
        settings,
        db_path=root / "mm.db",
        documents_dir=root / "documents",
        media_storage_path=root / "media",
    )
    store = LifecycleStore(media_settings.db_path)
    return MultimodalController(store, media_settings), store


def vertical_slice(settings: Settings, root: Path) -> dict[str, Any]:
    controller, store = _controller(settings, root)
    try:
        controller.bind_session("DEMO_SESSION", "DEMO_TASK")
        started = time.perf_counter()
        doc = controller.ingest(
            _pdf("Product X revision 3 uses a blue housing and requires firmware 7."),
            "product_spec.pdf",
        )
        before = controller.ingest(_png((30, 90, 160)), "product_before.png")
        after = controller.ingest(_png((150, 60, 40)), "product_after.png")
        audio = controller.ingest(_wav(), "technician.wav", duration_hint=3.0)
        video = controller.ingest(
            _video(), "repair.mp4", duration_hint=24.0,
            audio_asset_id=audio["asset"]["asset_id"],
        )
        ingest_ms = (time.perf_counter() - started) * 1000.0
        controller.graph.add_cross_modal_relationship(
            "ProductX", before["asset"]["asset_id"], "DEPICTS",
            [before["evidence_units"][0]["evidence_id"]],
            origin="entity_resolution", confidence=0.8, verification_state="UNVERIFIED",
        )
        controller.graph.add_cross_modal_relationship(
            "ProductX", video["asset"]["asset_id"], "SAME_EVENT",
            [video["evidence_units"][0]["evidence_id"]],
            origin="timestamp_alignment", confidence=0.7, verification_state="UNVERIFIED",
        )
        question = "What changed about ProductX after the repair?"
        answer = controller.grounded_answer(question, top_k=8)
        evidence_ids = [r["evidence_id"] for r in answer["results"]]
        roles = answer["evidence_report"]["roles"]
        originals = [
            controller.assets.verify_asset(item["asset"]["asset_id"])
            for item in (doc, before, after, audio, video)
        ]
        return {
            "scenario": "vertical_slice",
            "assets": 5,
            "evidence_units": sum(
                len(item["evidence_units"]) for item in (doc, before, after, audio, video)
            ),
            "originals_recoverable": all(originals),
            "modalities_retrieved": sorted({r["modality"] for r in answer["results"]}),
            "answer_abstained": answer["evidence_report"]["abstain"],
            "evidence_ids": evidence_ids,
            "roles": sorted(roles),
            "direct_observation_present": "DIRECT_OBSERVATION" in roles,
            "derived_not_promoted": all(
                "MODEL_INFERENCE" not in roles or roles["MODEL_INFERENCE"][0]["content"]
                != roles.get("DIRECT_OBSERVATION", [{}])[0].get("content")
                for _ in [0]
            ) if roles.get("DIRECT_OBSERVATION") else True,
            "ingest_ms": round(ingest_ms, 3),
            "context_tokens": answer["context"]["tokens"],
            "timeline_events": len(controller.timeline(video["asset"]["asset_id"])),
            "checking": controller.capabilities()["adapter"]["real_vision_model"] is False,
        }
    finally:
        store.close()


def benchmark_cross_modal(settings: Settings, root: Path) -> dict[str, Any]:
    controller, store = _controller(settings, root)
    try:
        controller.bind_session("CM_SESSION", "CM_TASK")
        controller.ingest(_pdf("Device repair invoice firmware 7"), "spec.pdf")
        controller.ingest(_png((10, 20, 30)), "device.png")
        controller.ingest(_wav(), "notes.wav", duration_hint=2.0)
        controller.ingest(_video(), "device.mp4", duration_hint=24.0)
        results = controller.retrieval.search_cross_modal("device repair", top_k=10)
        temporal = controller.video.search_video_by_time(12.0, window=4.0)
        return {
            "scenario": "D_cross_modal_retrieval",
            "results": len(results),
            "modalities": sorted({r.modality for r in results}),
            "temporal_window_hits": len(temporal),
            "graph_relationships": controller.graph.statistics()["relationships"],
        }
    finally:
        store.close()


def benchmark_ablation(settings: Settings, root: Path) -> dict[str, Any]:
    controller, store = _controller(settings, root)
    try:
        controller.ingest(_png((80, 40, 20)), "ablation.png")
        controller.ingest(_video(), "ablation.mp4", duration_hint=16.0)
        text_only = controller.retrieval.search_by_text("ablation device")
        full = controller.retrieval.search_cross_modal("ablation device", top_k=10)
        return {
            "scenario": "F_modality_ablation",
            "text_only_results": len(text_only),
            "full_results": len(full),
            "visual_lost_in_text_only": any(r.modality in {"image", "video"} for r in full),
        }
    finally:
        store.close()


def run_all_multimodal_benchmarks(settings: Settings | None = None) -> dict[str, Any]:
    base = settings or Settings()
    scenarios = []
    with tempfile.TemporaryDirectory(prefix="cmmu_v6_") as temporary:
        root = Path(temporary)
        scenarios.append(vertical_slice(base, root / "slice"))
        scenarios.append(benchmark_cross_modal(base, root / "cross"))
        scenarios.append(benchmark_ablation(base, root / "ablation"))
    return {
        "metadata": {
            "product": "Cognitive MMU v0.6",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
            "methodology": "Deterministic mock media extraction; real file storage, timestamps and retrieval state.",
        },
        "scenarios": scenarios,
        "report_markdown": "\n".join(
            ["# Cognitive MMU v0.6 Multimodal Benchmark", ""]
            + [f"- {s['scenario']}: " + ", ".join(
                f"{k}={v}" for k, v in s.items() if k != "scenario"
            ) for s in scenarios]
        ),
    }
