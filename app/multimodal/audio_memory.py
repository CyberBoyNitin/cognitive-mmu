"""Audio memory: timestamped segments, transcripts and original references."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.config import Settings
from ..memory_lifecycle.store import LifecycleStore
from .allocator import MultimodalAllocator
from .asset_registry import AssetRegistry, MediaAsset
from .evidence import EvidenceUnit


class AudioMemory:
    def __init__(
        self, store: LifecycleStore, assets: AssetRegistry,
        allocator: MultimodalAllocator, settings: Settings | None = None,
    ) -> None:
        self.store = store
        self.assets = assets
        self.allocator = allocator
        self.settings = settings or Settings()

    def ingest_audio(
        self, data: bytes, filename: str, *, session_id: str = "", task_id: str = "",
        duration_hint: float | None = None, tenant_id: str = "default",
    ) -> tuple[MediaAsset, list[EvidenceUnit]]:
        asset = self.assets.register_asset(
            data, filename, "audio", session_id=session_id, tenant_id=tenant_id,
            source_type="upload",
        )
        duration = duration_hint or 0.0
        sample_rate = 0
        channels = 0
        try:
            import soundfile as sf

            info = sf.info(Path(asset.storage_location))
            duration = float(info.duration)
            sample_rate = int(info.samplerate)
            channels = int(info.channels)
        except Exception:
            pass
        if duration <= 0:
            duration = max(1.0, len(data) / 16000.0)
        units = [
            self.allocator.create_evidence(
                asset, "audio", "ORIGINAL_MEDIA",
                content=f"original audio {filename}",
                extraction_method="original_asset", evidence_quality=1.0,
                timestamp_start=0.0, timestamp_end=duration,
                modality_fields={"duration": duration, "sample_rate": sample_rate,
                                 "channels": channels},
                embedding_text=f"audio {filename}" if self.settings.enable_audio_embeddings else None,
                task_id=task_id,
            )
        ]
        original = units[0]
        segment = self.settings.max_audio_segment_seconds
        for index, start in enumerate(range(0, int(duration), segment)):
            end = min(duration, start + segment)
            parent = self.allocator.create_evidence(
                asset, "audio", "AUDIO_SEGMENT",
                content=f"audio segment {start}-{end:.1f}s",
                parent_evidence_id=original.evidence_id,
                timestamp_start=float(start), timestamp_end=float(end),
                sequence_index=index, extraction_method="duration_segmentation",
                evidence_quality=0.9,
                modality_fields={"speaker_label": f"speaker_{(index % 2) + 1}",
                                 "language": "unknown", "label_is_not_identity": True},
                task_id=task_id,
            )
            units.append(parent)
            if self.settings.enable_audio_transcription:
                transcript = (
                    f"Transcript placeholder for {filename} segment {index}; "
                    "speech recognition adapter unavailable, do not treat as verified."
                )
                units.append(
                    self.allocator.create_evidence(
                        asset, "audio", "AUDIO_TRANSCRIPT", content=transcript,
                        parent_evidence_id=parent.evidence_id,
                        timestamp_start=float(start), timestamp_end=float(end),
                        sequence_index=index,
                        extraction_method="mock_transcription_unavailable",
                        extraction_status="UNAVAILABLE", evidence_quality=0.0,
                        task_id=task_id,
                    )
                )
        self.assets.update_asset_metadata(asset.asset_id, ingestion_status="COMPLETED")
        return asset, units

    def segment_audio(self, asset_id: str) -> list[EvidenceUnit]:
        return self.allocator.list_evidence(asset_id, representation_type="AUDIO_SEGMENT")

    def transcribe_audio(self, asset_id: str) -> list[EvidenceUnit]:
        return self.allocator.list_evidence(asset_id, representation_type="AUDIO_TRANSCRIPT")

    def align_transcript(self, evidence_id: str) -> dict[str, Any] | None:
        row = self.store.get("evidence_units", "evidence_id", evidence_id)
        return row if row else None

    def analyze_audio_events(self, asset_id: str) -> list[EvidenceUnit]:
        return self.allocator.list_evidence(asset_id, representation_type="AUDIO_SEGMENT")

    def embed_audio(self, unit: EvidenceUnit) -> str | None:
        return unit.embedding_reference

    def search_audio(self, query: str, top_k: int = 8) -> list[EvidenceUnit]:
        results = []
        for unit in self.allocator.list_evidence(modality="audio", limit=1000):
            score = sum(1 for term in query.lower().split() if term in unit.content_reference.lower())
            if score:
                results.append((score, unit))
        results.sort(key=lambda pair: (-pair[0], pair[1].evidence_id))
        return [unit for _, unit in results[:top_k]]

    def retrieve_audio_evidence(
        self, asset_id: str, start: float | None = None, end: float | None = None
    ) -> list[EvidenceUnit]:
        units = self.allocator.list_evidence(asset_id, representation_type="AUDIO_SEGMENT")
        if start is None and end is None:
            return units
        return [
            u for u in units
            if (start is None or u.timestamp_end >= start)
            and (end is None or u.timestamp_start <= end)
        ]
