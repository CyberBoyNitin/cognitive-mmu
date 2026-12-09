"""Image memory: original asset + traceable derived representations."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from PIL import Image

from ..core.config import Settings
from ..memory_lifecycle.store import LifecycleStore
from .allocator import MultimodalAllocator
from .asset_registry import AssetRegistry, MediaAsset
from .evidence import EvidenceUnit


class ImageMemory:
    def __init__(
        self,
        store: LifecycleStore,
        assets: AssetRegistry,
        allocator: MultimodalAllocator,
        settings: Settings | None = None,
    ) -> None:
        self.store = store
        self.assets = assets
        self.allocator = allocator
        self.settings = settings or Settings()

    def ingest_image(
        self, data: bytes, filename: str, *, session_id: str = "", task_id: str = "",
        captured_at: str = "", tenant_id: str = "default",
    ) -> tuple[MediaAsset, list[EvidenceUnit]]:
        asset = self.assets.register_asset(
            data, filename, "image", session_id=session_id, tenant_id=tenant_id,
            captured_at=captured_at, source_type="upload",
        )
        path = Path(asset.storage_location)
        width = height = 0
        try:
            with Image.open(path) as image:
                width, height = image.size
        except Exception:
            pass
        units = [
            self.allocator.create_evidence(
                asset, "image", "ORIGINAL_MEDIA",
                content=f"original image {filename}", extraction_method="original_asset",
                evidence_quality=1.0,
                modality_fields={"width": width, "height": height},
                embedding_text=f"image {filename}" if self.settings.enable_image_embeddings else None,
                task_id=task_id,
            )
        ]
        original = units[0]
        description = (
            f"Image {filename} dimensions {width}x{height}; visual details require "
            "inspection of the original image."
        )
        units.append(
            self.allocator.create_evidence(
                asset, "image", "IMAGE_DESCRIPTION", content=description,
                parent_evidence_id=original.evidence_id,
                extraction_method="mock_vision_descriptor_v1",
                evidence_quality=0.2,
                provenance={"asset_id": asset.asset_id, "derived_from": original.evidence_id,
                            "status": "MODEL_INFERENCE_UNVERIFIED"},
                embedding_text=description if self.settings.enable_image_embeddings else None,
                task_id=task_id,
            )
        )
        if self.settings.enable_ocr:
            units.append(
                self.allocator.create_evidence(
                    asset, "image", "OCR_TEXT",
                    content=f"OCR unavailable in mock adapter for {filename}",
                    parent_evidence_id=original.evidence_id,
                    extraction_method="mock_ocr_unavailable",
                    extraction_status="UNAVAILABLE", evidence_quality=0.0,
                    task_id=task_id,
                )
            )
        if self.settings.enable_image_memory and width and height:
            crop = {
                "x": 0, "y": 0, "width": width // 2, "height": height // 2,
            }
            units.append(
                self.allocator.create_evidence(
                    asset, "image", "IMAGE_CROP", content=f"upper-left crop of {filename}",
                    parent_evidence_id=original.evidence_id, bounding_box=crop,
                    extraction_method="deterministic_crop", evidence_quality=0.5,
                    modality_fields=crop, task_id=task_id,
                )
            )
        self.assets.update_asset_metadata(asset.asset_id, ingestion_status="COMPLETED")
        return asset, units

    def describe_image(self, unit: EvidenceUnit) -> str:
        return unit.content_reference

    def extract_image_text(self, asset_id: str) -> list[EvidenceUnit]:
        return self.allocator.list_evidence(
            asset_id, representation_type="OCR_TEXT"
        )

    def create_image_crops(self, asset_id: str) -> list[EvidenceUnit]:
        return self.allocator.list_evidence(
            asset_id, representation_type="IMAGE_CROP"
        )

    def embed_image(self, unit: EvidenceUnit) -> str | None:
        return unit.embedding_reference or None

    def search_images(self, query: str, top_k: int = 8) -> list[EvidenceUnit]:
        vector_hits = self.allocator.embeddings.search("image", query, top_k)
        by_evidence = {h["evidence_id"]: h["score"] for h in vector_hits}
        results = []
        for unit in self.allocator.list_evidence(modality="image", limit=1000):
            text = unit.content_reference.lower()
            score = sum(1 for term in query.lower().split() if term in text)
            score += by_evidence.get(unit.evidence_id, 0.0)
            if score > 0:
                results.append((score, unit))
        results.sort(key=lambda pair: (-pair[0], pair[1].evidence_id))
        return [unit for _, unit in results[:top_k]]

    def retrieve_image_evidence(self, evidence_id: str) -> dict[str, Any] | None:
        rows = self.store.rows("evidence_units", {"evidence_id": evidence_id}, limit=1)
        if not rows:
            return None
        unit = EvidenceUnit.from_row(rows[0])
        return {
            "evidence": unit.to_dict(),
            "original_available": self.assets.verify_asset(unit.asset_id),
            "original_location": (
                self.assets.get_asset(unit.asset_id).storage_location
                if self.assets.get_asset(unit.asset_id) else ""
            ),
        }
