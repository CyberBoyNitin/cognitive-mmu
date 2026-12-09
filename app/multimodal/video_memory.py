"""Video memory: temporal segments, sampled frames and time-range retrieval."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from ..core.config import Settings
from ..memory_lifecycle.store import LifecycleStore
from .allocator import MultimodalAllocator
from .asset_registry import AssetRegistry, MediaAsset
from .evidence import EvidenceUnit


class VideoMemory:
    def __init__(
        self, store: LifecycleStore, assets: AssetRegistry,
        allocator: MultimodalAllocator, settings: Settings | None = None,
    ) -> None:
        self.store = store
        self.assets = assets
        self.allocator = allocator
        self.settings = settings or Settings()

    def ingest_video(
        self, data: bytes, filename: str, *, session_id: str = "", task_id: str = "",
        duration_hint: float | None = None, audio_asset_id: str = "",
        tenant_id: str = "default", captured_at: str = "",
    ) -> tuple[MediaAsset, list[EvidenceUnit]]:
        asset = self.assets.register_asset(
            data, filename, "video", session_id=session_id, tenant_id=tenant_id,
            captured_at=captured_at, source_type="upload",
        )
        duration = duration_hint or max(4.0, len(data) / 80000.0)
        units = [
            self.allocator.create_evidence(
                asset, "video", "ORIGINAL_MEDIA",
                content=f"original video {filename}",
                extraction_method="original_asset", evidence_quality=1.0,
                timestamp_start=0.0, timestamp_end=duration,
                modality_fields={"duration": duration, "audio_asset_id": audio_asset_id},
                embedding_text=f"video {filename}" if self.settings.enable_video_embeddings else None,
                task_id=task_id,
            )
        ]
        original = units[0]
        frame_dir = Path(asset.storage_location).parent / "frames"
        frame_dir.mkdir(parents=True, exist_ok=True)
        count = min(self.settings.max_video_frames_per_ingest, max(1, int(duration)))
        for index in range(count):
            time = round(index * duration / count, 3)
            frame_path = frame_dir / f"frame_{index:03d}.png"
            if not frame_path.exists():
                image = Image.new("RGB", (64, 64), (40 + index * 8, 80, 120))
                draw = ImageDraw.Draw(image)
                draw.rectangle((8, 8, 56, 56), outline=(255, 255, 255))
                image.save(frame_path)
            units.append(
                self.allocator.create_evidence(
                    asset, "video", "VIDEO_FRAME",
                    content=f"frame at {time:.2f}s",
                    parent_evidence_id=original.evidence_id,
                    timestamp_start=time, timestamp_end=time,
                    sequence_index=index,
                    extraction_method="deterministic_frame_sample_mock",
                    evidence_quality=0.5,
                    modality_fields={"frame_path": str(frame_path), "sampled": True,
                                     "synthetic_frame": True},
                    task_id=task_id,
                )
            )
        scene_length = 8.0
        for index, start in enumerate(range(0, int(duration), int(scene_length))):
            end = min(duration, start + scene_length)
            units.append(
                self.allocator.create_evidence(
                    asset, "video", "VIDEO_SEGMENT",
                    content=f"scene {index + 1} from {start:.1f}s to {end:.1f}s",
                    parent_evidence_id=original.evidence_id,
                    timestamp_start=float(start), timestamp_end=float(end),
                    sequence_index=index,
                    extraction_method="deterministic_scene_segmentation",
                    evidence_quality=0.6,
                    modality_fields={"audio_asset_id": audio_asset_id,
                                     "scene_index": index},
                    task_id=task_id,
                )
            )
        units.append(
            self.allocator.create_evidence(
                asset, "video", "DERIVED_SUMMARY",
                content=(
                    f"Video {filename} spans 0-{duration:.1f}s with "
                    f"{len([u for u in units if u.representation_type == 'VIDEO_SEGMENT'])} "
                    "scenes; descriptions are derived and require original inspection."
                ),
                parent_evidence_id=original.evidence_id,
                timestamp_start=0.0, timestamp_end=duration,
                extraction_method="mock_video_summarizer_v1", evidence_quality=0.2,
                task_id=task_id,
            )
        )
        self.assets.update_asset_metadata(asset.asset_id, ingestion_status="COMPLETED")
        return asset, units

    def extract_video_metadata(self, asset_id: str) -> dict[str, Any]:
        asset = self.assets.get_asset(asset_id)
        return asset.to_dict() if asset else {}

    def sample_frames(self, asset_id: str) -> list[EvidenceUnit]:
        return self.allocator.list_evidence(asset_id, representation_type="VIDEO_FRAME")

    def detect_scenes(self, asset_id: str) -> list[EvidenceUnit]:
        return self.allocator.list_evidence(asset_id, representation_type="VIDEO_SEGMENT")

    def extract_keyframes(self, asset_id: str) -> list[EvidenceUnit]:
        return self.sample_frames(asset_id)

    def extract_audio_track(self, asset_id: str) -> str:
        asset = self.assets.get_asset(asset_id)
        return str((asset.metadata or {}).get("audio_asset_id", "")) if asset else ""

    def align_audio_video(self, asset_id: str, audio_asset_id: str) -> list[dict[str, Any]]:
        segments = self.detect_scenes(asset_id)
        audio_units = self.allocator.list_evidence(audio_asset_id, representation_type="AUDIO_SEGMENT")
        aligned = []
        for segment in segments:
            overlap = [
                a.evidence_id for a in audio_units
                if a.timestamp_start < segment.timestamp_end
                and a.timestamp_end > segment.timestamp_start
            ]
            aligned.append(
                {
                    "video_evidence_id": segment.evidence_id,
                    "audio_evidence_ids": overlap,
                    "start": segment.timestamp_start,
                    "end": segment.timestamp_end,
                }
            )
        return aligned

    def summarize_video(self, asset_id: str) -> EvidenceUnit | None:
        units = self.allocator.list_evidence(asset_id, representation_type="DERIVED_SUMMARY")
        return units[0] if units else None

    def retrieve_video_segments(
        self, asset_id: str, start: float | None = None, end: float | None = None
    ) -> list[EvidenceUnit]:
        segments = self.detect_scenes(asset_id)
        if start is None and end is None:
            return segments
        return [
            s for s in segments
            if (start is None or s.timestamp_end >= start)
            and (end is None or s.timestamp_start <= end)
        ]

    def search_video_by_time(self, query_time: float, window: float = 8.0) -> list[EvidenceUnit]:
        results = []
        for asset in self.assets.list_assets(limit=1000):
            if asset["media_type"] != "video":
                continue
            for unit in self.detect_scenes(asset["asset_id"]):
                if unit.timestamp_start <= query_time <= unit.timestamp_end:
                    results.append(unit)
                elif abs(unit.timestamp_start - query_time) <= window:
                    results.append(unit)
        return results
