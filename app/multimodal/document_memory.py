"""Document/PDF memory v2 with page, table and figure source references."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..core.config import Settings
from ..memory_lifecycle.store import LifecycleStore
from .allocator import MultimodalAllocator
from .asset_registry import AssetRegistry, MediaAsset
from .evidence import EvidenceUnit


class DocumentMemory:
    def __init__(
        self, store: LifecycleStore, assets: AssetRegistry,
        allocator: MultimodalAllocator, settings: Settings | None = None,
    ) -> None:
        self.store = store
        self.assets = assets
        self.allocator = allocator
        self.settings = settings or Settings()

    def ingest_document(
        self, data: bytes, filename: str, *, session_id: str = "", task_id: str = "",
        tenant_id: str = "default",
    ) -> tuple[MediaAsset, list[EvidenceUnit]]:
        media_type = "structured" if Path(filename).suffix.lower() in {".json", ".csv", ".yaml", ".yml"} else "document"
        asset = self.assets.register_asset(
            data, filename, media_type, session_id=session_id, tenant_id=tenant_id,
            source_type="upload",
        )
        pages: list[tuple[int, str]] = []
        suffix = Path(filename).suffix.lower()
        if suffix == ".pdf":
            try:
                from pypdf import PdfReader

                reader = PdfReader(str(Path(asset.storage_location)))
                pages = [
                    (index + 1, page.extract_text() or "")
                    for index, page in enumerate(reader.pages)
                ]
            except Exception:
                pages = [(1, "PDF text extraction unavailable; original preserved.")]
        else:
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                text = ""
            size = max(512, self.settings.page_size)
            pages = [(1, text[i:i + size]) for i in range(0, len(text), size)] or [(1, "")]
        units: list[EvidenceUnit] = []
        for page_number, text in pages:
            page_unit = self.allocator.create_evidence(
                asset, "text" if media_type == "document" else "structured",
                "STRUCTURED_EXTRACTION" if media_type == "structured" else "OCR_TEXT",
                content=text, document_page=page_number,
                extraction_method="pypdf_text" if suffix == ".pdf" else "utf8_text",
                evidence_quality=0.9 if text.strip() else 0.1,
                modality_fields={"page_number": page_number},
                embedding_text=text[:4000] if text.strip() else None,
                task_id=task_id,
            )
            units.append(page_unit)
            for match in re.finditer(r"(Figure|Table|Chart)\s+(\d+)", text, re.I):
                units.append(
                    self.allocator.create_evidence(
                        asset, "document" if media_type == "document" else "structured",
                        "STRUCTURED_EXTRACTION",
                        content=f"{match.group(1)} {match.group(2)} referenced on page {page_number}",
                        parent_evidence_id=page_unit.evidence_id,
                        document_page=page_number,
                        extraction_method="reference_extraction", evidence_quality=0.5,
                        modality_fields={"reference": match.group(0),
                                         "figure_or_table": match.group(1).lower()},
                        task_id=task_id,
                    )
                )
            for line in text.splitlines():
                if "|" in line or "\t" in line:
                    units.append(
                        self.allocator.create_evidence(
                            asset, "structured", "STRUCTURED_EXTRACTION",
                            content=line[:1000], parent_evidence_id=page_unit.evidence_id,
                            document_page=page_number,
                            extraction_method="table_line_extraction",
                            evidence_quality=0.6, task_id=task_id,
                        )
                    )
        self.assets.update_asset_metadata(asset.asset_id, ingestion_status="COMPLETED")
        return asset, units

    def get_page_evidence(self, asset_id: str, page: int) -> list[EvidenceUnit]:
        units = self.allocator.list_evidence(asset_id, limit=1000)
        return [u for u in units if u.document_page == page]

    def get_figures(self, asset_id: str) -> list[EvidenceUnit]:
        return [
            u for u in self.allocator.list_evidence(asset_id, limit=1000)
            if u.modality_fields.get("figure_or_table") in {"figure", "table", "chart"}
        ]
