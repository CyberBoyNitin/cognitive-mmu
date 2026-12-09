"""Cross-modal retrieval with modality detection, graph expansion and RRF."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore
from .allocator import MultimodalAllocator
from .asset_registry import AssetRegistry
from .cross_modal_graph import CrossModalGraph
from .embedding_registry import EmbeddingRegistry
from .evidence import EvidenceUnit
from .temporal_memory import TemporalMemory

_TIME_RE = re.compile(r"(\d{1,2}):(\d{2})")
_MODAL_WORDS = {
    "image": {"image", "photo", "picture", "screenshot"},
    "audio": {"audio", "recording", "speaker", "sound"},
    "video": {"video", "frame", "scene", "timestamp"},
    "document": {"pdf", "document", "page", "invoice", "specification"},
    "structured": {"table", "csv", "json", "record"},
}


@dataclass
class MultimodalResult:
    evidence_id: str
    asset_id: str
    modality: str
    representation_type: str
    content: str
    score: float
    method: str
    reason: str
    signals: dict[str, float]
    source_hash: str
    timestamp_start: float
    timestamp_end: float
    access_scope: str

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.__dict__,
            "score": round(self.score, 6),
            "signals": {k: round(v, 6) for k, v in self.signals.items()},
            "timestamp_start": self.timestamp_start if self.timestamp_start >= 0 else None,
            "timestamp_end": self.timestamp_end if self.timestamp_end >= 0 else None,
        }


class CrossModalRetrieval:
    def __init__(
        self,
        store: LifecycleStore,
        assets: AssetRegistry,
        allocator: MultimodalAllocator,
        graph: CrossModalGraph,
        embeddings: EmbeddingRegistry,
        temporal: TemporalMemory,
        settings: Settings | None = None,
    ) -> None:
        self.store = store
        self.assets = assets
        self.allocator = allocator
        self.graph = graph
        self.embeddings = embeddings
        self.temporal = temporal
        self.settings = settings or Settings()
        self.calls = 0

    def _understand(self, query: str) -> dict[str, Any]:
        lowered = query.lower()
        modalities = [m for m, words in _MODAL_WORDS.items() if words & set(re.findall(r"\w+", lowered))]
        match = _TIME_RE.search(query)
        seconds = None
        if match:
            seconds = int(match.group(1)) * 60 + int(match.group(2))
        entities = [
            token for token in re.findall(r"\b[A-Z][A-Za-z0-9_-]{2,}\b|\b[A-Z]{2,}-\d+\b", query)
        ]
        return {"modalities": modalities, "time_seconds": seconds, "entities": entities}

    def _result(self, unit: EvidenceUnit, score: float, method: str, reason: str,
                signals: dict[str, float] | None = None) -> MultimodalResult:
        return MultimodalResult(
            evidence_id=unit.evidence_id, asset_id=unit.asset_id,
            modality=unit.modality, representation_type=unit.representation_type,
            content=unit.content_reference, score=score, method=method, reason=reason,
            signals=signals or {"lexical": score}, source_hash=unit.source_hash,
            timestamp_start=unit.timestamp_start, timestamp_end=unit.timestamp_end,
            access_scope=unit.access_scope,
        )

    def _rank(self, results: list[MultimodalResult], top_k: int) -> list[MultimodalResult]:
        results.sort(key=lambda r: (-r.score, r.evidence_id))
        return results[:top_k]

    def search_by_text(self, query: str, top_k: int = 8) -> list[MultimodalResult]:
        return self.search_cross_modal(query, top_k=top_k, modalities=["text", "code"])

    def search_by_image(self, query: str, top_k: int = 8) -> list[MultimodalResult]:
        return self.search_cross_modal(query, top_k=top_k, modalities=["image"])

    def search_by_audio(self, query: str, top_k: int = 8) -> list[MultimodalResult]:
        return self.search_cross_modal(query, top_k=top_k, modalities=["audio"])

    def search_by_video(self, query: str, top_k: int = 8) -> list[MultimodalResult]:
        return self.search_cross_modal(query, top_k=top_k, modalities=["video"])

    def search_cross_modal(
        self, query: str, top_k: int = 8, modalities: list[str] | None = None
    ) -> list[MultimodalResult]:
        self.calls += 1
        understanding = self._understand(query)
        selected = modalities or understanding["modalities"]
        fused: dict[str, tuple[float, MultimodalResult]] = {}
        lexical_lists: list[list[EvidenceUnit]] = []
        for unit in self.allocator.list_evidence(limit=5000):
            if selected and unit.modality not in selected:
                continue
            if unit.access_scope in {"private", "restricted"}:
                continue
            text = unit.content_reference.lower()
            score = sum(
                1 for term in re.findall(r"\w+", query.lower()) if term in text
            )
            if score or not selected:
                lexical_lists.append([unit])
                result = self._result(unit, float(score), "lexical", "query term overlap")
                fused[unit.evidence_id] = (1.0 / 61 + score * 0.01, result)
        # Entity and temporal signals.
        for entity in understanding["entities"]:
            for row in self.store.rows("cross_modal_relationships", limit=5000):
                if entity.lower() in str(row.get("metadata_json", "")).lower():
                    for ref in row.get("evidence_refs", []) or []:
                        unit_row = self.store.get("evidence_units", "evidence_id", ref)
                        if not unit_row:
                            continue
                        unit = EvidenceUnit.from_row(unit_row)
                        result = self._result(
                            unit, 0.5, "graph_entity", f"shared entity {entity}",
                            {"entity": 1.0, "provenance": row.get("confidence", 0.5)},
                        )
                        old, _ = fused.get(ref, (0.0, result))
                        fused[ref] = (old + 1.0 / 62, result)
        if understanding["time_seconds"] is not None:
            for event in self.temporal.query_range(
                understanding["time_seconds"] - 8, understanding["time_seconds"] + 8
            ):
                row = self.store.get("evidence_units", "evidence_id", event.get("evidence_id", ""))
                if not row:
                    continue
                unit = EvidenceUnit.from_row(row)
                result = self._result(
                    unit, 0.8, "temporal", f"near {understanding['time_seconds']}s",
                    {"temporal": 1.0},
                )
                old, _ = fused.get(unit.evidence_id, (0.0, result))
                fused[unit.evidence_id] = (old + 1.0 / 63, result)
        ranked = sorted(fused.values(), key=lambda item: (-item[0], item[1].evidence_id))
        return self.rerank_multimodal_results(
            [result for _, result in ranked], query, top_k
        )

    def retrieve_multimodal_evidence(self, query: str, top_k: int = 8) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self.search_cross_modal(query, top_k)]

    def rerank_multimodal_results(
        self, results: list[MultimodalResult], query: str, top_k: int = 8
    ) -> list[MultimodalResult]:
        understanding = self._understand(query)
        for result in results:
            signals = dict(result.signals)
            signals["modality_match"] = (
                1.0 if understanding["modalities"] and result.modality in understanding["modalities"]
                else 0.5
            )
            signals["provenance"] = 1.0 if result.source_hash else 0.0
            result.signals = signals
            result.score = sum(signals.values()) / max(1, len(signals))
        return self._rank(results, top_k)
