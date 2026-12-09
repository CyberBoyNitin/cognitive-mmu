"""Canonical Evidence Unit — the v0.6 data model."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..memory.page import utc_now

MODALITIES = {"text", "code", "image", "audio", "video", "structured"}
REPRESENTATIONS = {
    "ORIGINAL_MEDIA", "TRANSCRIPT", "OCR_TEXT", "IMAGE_DESCRIPTION",
    "IMAGE_CROP", "VIDEO_FRAME", "VIDEO_SEGMENT", "AUDIO_SEGMENT",
    "AUDIO_TRANSCRIPT", "STRUCTURED_EXTRACTION", "DERIVED_SUMMARY", "EMBEDDING",
}
EVIDENCE_ROLES = {
    "DIRECT_OBSERVATION", "TRANSCRIBED_CONTENT", "DOCUMENT_ASSERTION",
    "MODEL_INFERENCE", "USER_ASSERTION", "UNVERIFIED_DESCRIPTION",
}


@dataclass
class EvidenceUnit:
    evidence_id: str
    asset_id: str
    modality: str
    representation_type: str
    source_hash: str = ""
    parent_evidence_id: str = ""
    session_id: str = ""
    task_id: str = ""
    agent_id: str = "agent"
    tenant_id: str = "default"
    source_reference: str = ""
    source_location: str = ""
    timestamp_start: float = -1.0
    timestamp_end: float = -1.0
    document_page: int = -1
    bounding_box: dict[str, Any] = field(default_factory=dict)
    sequence_index: int = 0
    content_reference: str = ""
    embedding_reference: str = ""
    encoder_fingerprint: str = ""
    extraction_method: str = ""
    extraction_status: str = "COMPLETED"
    evidence_quality: float = 0.0
    provenance: dict[str, Any] = field(default_factory=dict)
    access_scope: str = "session"
    created_at: str = field(default_factory=utc_now)
    version: int = 1
    modality_fields: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.__dict__,
            "timestamp_start": self.timestamp_start if self.timestamp_start >= 0 else None,
            "timestamp_end": self.timestamp_end if self.timestamp_end >= 0 else None,
            "document_page": self.document_page if self.document_page >= 0 else None,
        }

    @staticmethod
    def from_row(row: dict[str, Any]) -> "EvidenceUnit":
        return EvidenceUnit(
            evidence_id=row["evidence_id"], asset_id=row["asset_id"],
            modality=row["modality"], representation_type=row["representation_type"],
            source_hash=row.get("source_hash", ""),
            parent_evidence_id=row.get("parent_evidence_id", ""),
            session_id=row.get("session_id", ""), task_id=row.get("task_id", ""),
            agent_id=row.get("agent_id", "agent"), tenant_id=row.get("tenant_id", "default"),
            source_reference=row.get("source_reference", ""),
            source_location=row.get("source_location", ""),
            timestamp_start=float(row.get("timestamp_start", -1)),
            timestamp_end=float(row.get("timestamp_end", -1)),
            document_page=int(row.get("document_page", -1)),
            bounding_box=row.get("bounding_box", {}) or {},
            sequence_index=int(row.get("sequence_index", 0)),
            content_reference=row.get("content_reference", ""),
            embedding_reference=row.get("embedding_reference", ""),
            encoder_fingerprint=row.get("encoder_fingerprint", ""),
            extraction_method=row.get("extraction_method", ""),
            extraction_status=row.get("extraction_status", "COMPLETED"),
            evidence_quality=float(row.get("evidence_quality", 0)),
            provenance=row.get("provenance", {}) or {},
            access_scope=row.get("access_scope", "session"),
            created_at=row.get("created_at", utc_now()),
            version=int(row.get("version", 1)),
            modality_fields=row.get("modality_fields", {}) or {},
            metadata=row.get("metadata", {}) or {},
        )
