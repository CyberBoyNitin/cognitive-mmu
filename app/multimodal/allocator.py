"""Modality-aware allocation of canonical Evidence Units."""
from __future__ import annotations

from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore
from .asset_registry import MediaAsset
from .embedding_registry import EmbeddingRegistry
from .evidence import EvidenceUnit


class MultimodalAllocator:
    def __init__(
        self,
        store: LifecycleStore,
        settings: Settings | None = None,
        embeddings: EmbeddingRegistry | None = None,
    ) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.embeddings = embeddings or EmbeddingRegistry(store, self.settings)

    def create_evidence(
        self,
        asset: MediaAsset,
        modality: str,
        representation_type: str,
        *,
        content: str = "",
        parent_evidence_id: str = "",
        timestamp_start: float = -1.0,
        timestamp_end: float = -1.0,
        document_page: int = -1,
        bounding_box: dict[str, Any] | None = None,
        sequence_index: int = 0,
        extraction_method: str = "",
        extraction_status: str = "COMPLETED",
        evidence_quality: float = 0.0,
        provenance: dict[str, Any] | None = None,
        modality_fields: dict[str, Any] | None = None,
        embedding_text: str | None = None,
        access_scope: str | None = None,
        **metadata: Any,
    ) -> EvidenceUnit:
        unit = EvidenceUnit(
            evidence_id=f"EVD_{self.store.next_sequence('evidence_unit'):06d}",
            asset_id=asset.asset_id,
            modality=modality,
            representation_type=representation_type,
            source_hash=asset.checksum,
            parent_evidence_id=parent_evidence_id,
            session_id=asset.session_id,
            task_id=metadata.pop("task_id", ""),
            agent_id=metadata.pop("agent_id", "agent"),
            tenant_id=asset.tenant_id,
            source_reference=asset.storage_location,
            source_location=asset.original_filename,
            timestamp_start=timestamp_start,
            timestamp_end=timestamp_end,
            document_page=document_page,
            bounding_box=bounding_box or {},
            sequence_index=sequence_index,
            content_reference=content,
            extraction_method=extraction_method,
            extraction_status=extraction_status,
            evidence_quality=evidence_quality,
            provenance=provenance or {"asset_id": asset.asset_id},
            access_scope=access_scope or asset.retention_policy,
            modality_fields=modality_fields or {},
            metadata=metadata,
        )
        if embedding_text is not None:
            embedding = self.embeddings.embed(unit.evidence_id, modality, embedding_text)
            if embedding:
                unit.embedding_reference = embedding["embedding_id"]
                unit.encoder_fingerprint = embedding["encoder_id"]
        data = unit.to_dict()
        for key in ("bounding_box", "provenance", "modality_fields", "metadata"):
            data[f"{key}_json"] = data.pop(key)
        self.store.insert("evidence_units", **data)
        return unit

    def list_evidence(
        self,
        asset_id: str | None = None,
        modality: str | None = None,
        representation_type: str | None = None,
        limit: int = 500,
    ) -> list[EvidenceUnit]:
        where = {}
        if asset_id:
            where["asset_id"] = asset_id
        if modality:
            where["modality"] = modality
        if representation_type:
            where["representation_type"] = representation_type
        return [
            EvidenceUnit.from_row(row)
            for row in self.store.rows("evidence_units", where or None, "created_at", limit)
        ]
