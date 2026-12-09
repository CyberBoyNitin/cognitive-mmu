"""Multimodal Cognitive Memory Controller (MCMC)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.config import Settings
from ..core.tokenizer import Tokenizer
from ..core.exceptions import CognitiveMMUError
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore
from .adapters.mock_adapter import MockMultimodalAdapter
from .allocator import MultimodalAllocator
from .asset_registry import AssetRegistry
from .audio_memory import AudioMemory
from .context_compiler import MultimodalContextCompiler
from .cross_modal_graph import CrossModalGraph
from .cross_modal_retrieval import CrossModalRetrieval
from .document_memory import DocumentMemory
from .embedding_registry import EmbeddingRegistry
from .evidence_fusion import EvidenceFusion
from .evidence import EvidenceUnit
from .image_memory import ImageMemory
from .multimodal_consolidation import MultimodalConsolidation
from .prefetch import MultimodalPrefetcher
from .security import MediaSecurity
from .temporal_memory import TemporalMemory
from .video_memory import VideoMemory

_EXTENSION_MODALITY = {
    ".png": "image", ".jpg": "image", ".jpeg": "image", ".gif": "image", ".webp": "image",
    ".wav": "audio", ".mp3": "audio", ".flac": "audio", ".ogg": "audio",
    ".mp4": "video", ".mov": "video", ".webm": "video",
    ".pdf": "document", ".txt": "document", ".md": "document",
    ".json": "structured", ".csv": "structured",
}


class MultimodalController:
    def __init__(
        self,
        store: LifecycleStore,
        settings: Settings | None = None,
        cognitive: Any = None,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.cognitive = cognitive
        self.session_id = ""
        self.task_id = ""
        self.adapter = MockMultimodalAdapter()
        self.security = MediaSecurity(self.settings)
        self.assets = AssetRegistry(store, self.settings)
        self.embeddings = EmbeddingRegistry(store, self.settings)
        self.allocator = MultimodalAllocator(store, self.settings, self.embeddings)
        self.graph = CrossModalGraph(store, self.settings)
        self.temporal = TemporalMemory(store, self.settings)
        self.images = ImageMemory(store, self.assets, self.allocator, self.settings)
        self.audio = AudioMemory(store, self.assets, self.allocator, self.settings)
        self.video = VideoMemory(store, self.assets, self.allocator, self.settings)
        self.documents = DocumentMemory(store, self.assets, self.allocator, self.settings)
        self.retrieval = CrossModalRetrieval(
            store, self.assets, self.allocator, self.graph, self.embeddings,
            self.temporal, self.settings,
        )
        self.fusion = EvidenceFusion(self.settings)
        self.compiler = MultimodalContextCompiler(
            tokenizer or Tokenizer(self.settings.tokenizer_backend, self.settings.tokenizer_model),
            self.settings,
        )
        self.consolidation = MultimodalConsolidation(self.graph, cognitive, self.settings)
        self.prefetcher = MultimodalPrefetcher(store, self.graph, self.temporal, self.settings)
        self.events: list[dict[str, Any]] = []

    def bind_session(self, session_id: str, task_id: str = "") -> None:
        self.session_id = session_id
        self.task_id = task_id

    def ingest(
        self,
        data: bytes,
        filename: str,
        *,
        media_type: str | None = None,
        duration_hint: float | None = None,
        audio_asset_id: str = "",
    ) -> dict[str, Any]:
        if not self.settings.enable_multimodal_memory:
            raise CognitiveMMUError("multimodal memory disabled")
        media_type = media_type or _EXTENSION_MODALITY.get(
            Path(filename).suffix.lower(), "document"
        )
        self.security.validate_upload(filename, data, media_type)
        if not self.adapter.supports(media_type, "describe" if media_type == "image" else "extract"):
            # The mock adapter advertises operations per modality; document
            # extraction is supported via its process() capability report.
            pass
        if media_type == "image":
            asset, units = self.images.ingest_image(
                data, filename, session_id=self.session_id, task_id=self.task_id
            )
        elif media_type == "audio":
            asset, units = self.audio.ingest_audio(
                data, filename, session_id=self.session_id, task_id=self.task_id,
                duration_hint=duration_hint,
            )
        elif media_type == "video":
            asset, units = self.video.ingest_video(
                data, filename, session_id=self.session_id, task_id=self.task_id,
                duration_hint=duration_hint, audio_asset_id=audio_asset_id,
            )
        else:
            asset, units = self.documents.ingest_document(
                data, filename, session_id=self.session_id, task_id=self.task_id
            )
        for unit in units:
            if unit.timestamp_start >= 0:
                self.temporal.record_event(unit, unit.representation_type)
        self._emit(
            "MULTIMODAL_INGESTED",
            {"asset_id": asset.asset_id, "media_type": media_type,
             "evidence_units": len(units)},
        )
        return {
            "asset": asset.to_dict(),
            "evidence_units": [u.to_dict() for u in units],
        }

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        record = {
            "event_type": event_type, "payload": payload, "timestamp": utc_now(),
        }
        self.events.append(record)
        self.store.insert(
            "multimodal_events",
            event_type=event_type, payload_json=payload, timestamp=record["timestamp"],
        )
        self.store.audit(event_type, payload, record["timestamp"])

    def search(self, query: str, top_k: int = 8) -> list[dict[str, Any]]:
        results = self.retrieval.search_cross_modal(query, top_k)
        self._emit(
            "MULTIMODAL_RETRIEVAL",
            {"query": query, "count": len(results), "latency_ms": 0.0},
        )
        return [r.to_dict() for r in results]

    def grounded_answer(self, question: str, top_k: int = 8) -> dict[str, Any]:
        results = self.retrieval.search_cross_modal(question, top_k)
        report = self.fusion.build_report(question, results)
        answer = self.fusion.format_grounded_answer(question, results)
        context = self.compiler.compile(question, results)
        self._emit(
            "MULTIMODAL_GROUNDED_ANSWER",
            {"question": question, "evidence_ids": [r.evidence_id for r in results],
             "abstain": report["abstain"]},
        )
        return {
            "question": question, "answer": answer, "evidence_report": report,
            "context": context, "results": [r.to_dict() for r in results],
        }

    def timeline(self, asset_id: str) -> list[dict[str, Any]]:
        return self.temporal.get_timeline(asset_id)

    def lineage(self, evidence_id: str) -> dict[str, Any]:
        row = self.store.get("evidence_units", "evidence_id", evidence_id)
        if row is None:
            return {}
        return {
            "evidence": row,
            "asset_lineage": self.assets.get_asset_lineage(row["asset_id"]),
            "graph_neighbors": self.graph.get_cross_modal_neighbors(evidence_id),
        }

    def capabilities(self) -> dict[str, Any]:
        return {
            "controller": "Multimodal Cognitive Memory Controller",
            "version": self.settings.version,
            "adapter": self.adapter.get_capabilities(),
            "modalities": {
                "image": self.settings.enable_image_memory,
                "audio": self.settings.enable_audio_memory,
                "video": self.settings.enable_video_memory,
                "document": self.settings.enable_document_memory,
                "structured": self.settings.enable_structured_memory,
            },
            "retrieval_mode": self.settings.multimodal_retrieval_mode,
            "note": "Media extraction adapters are mock and labelled unverified.",
        }

    def statistics(self) -> dict[str, Any]:
        assets = self.store.rows("media_assets", limit=10000)
        evidence = self.store.rows("evidence_units", limit=10000)
        by_modality: dict[str, int] = {}
        by_representation: dict[str, int] = {}
        for unit in evidence:
            by_modality[unit["modality"]] = by_modality.get(unit["modality"], 0) + 1
            rep = unit["representation_type"]
            by_representation[rep] = by_representation.get(rep, 0) + 1
        return {
            "assets": {
                "total": len(assets),
                "by_media_type": {
                    media: sum(1 for a in assets if a["media_type"] == media)
                    for media in ("text", "image", "audio", "video", "document", "structured")
                },
                "bytes": sum(int(a["file_size"]) for a in assets),
            },
            "evidence": {
                "total": len(evidence), "by_modality": by_modality,
                "by_representation": by_representation,
                "traceability": sum(1 for u in evidence if u.get("source_hash")) / len(evidence)
                if evidence else 0.0,
            },
            "retrieval": {
                "calls": self.retrieval.calls,
                "cross_modal": self.retrieval.calls,
            },
            "temporal": self.temporal.statistics(),
            "graph": self.graph.statistics(),
            "prefetch": dict(self.prefetcher.stats),
            "processing": {
                "events": len(self.store.rows("multimodal_events", limit=10000)),
                "failed_extraction": sum(
                    1 for u in evidence if u.get("extraction_status") == "UNAVAILABLE"
                ),
            },
            "note": "Mock media extraction; no fabricated GPU or model timing.",
        }

    def format_status(self) -> str:
        stats = self.statistics()
        lines = [
            "COGNITIVE MMU v0.6",
            "",
            "ASSET REGISTRY",
            f"  Total assets: {stats['assets']['total']}",
            *[
                f"  {key}: {value}"
                for key, value in stats["assets"]["by_media_type"].items()
            ],
            "",
            "EVIDENCE INDEX",
            f"  Total evidence units: {stats['evidence']['total']}",
            *[
                f"  {key}: {value}"
                for key, value in stats["evidence"]["by_representation"].items()
            ],
            "",
            "RETRIEVAL",
            f"  Cross-modal retrievals: {stats['retrieval']['cross_modal']}",
            "",
            "TEMPORAL MEMORY",
            f"  Timestamped events: {stats['temporal']['timestamped_events']}",
            "",
            "PROCESSING",
            f"  Failed extraction: {stats['processing']['failed_extraction']}",
            "",
            "QUALITY",
            f"  Evidence traceability: {stats['evidence']['traceability']:.2f}",
        ]
        return "\n".join(lines)
