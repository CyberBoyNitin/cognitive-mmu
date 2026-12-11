"""Typed integrity schemas (v0.9)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..memory.page import utc_now

TRUST_STATES = {
    "VERIFIED", "PARTIALLY_VERIFIED", "UNVERIFIED", "OUTDATED",
    "CONFLICTED", "QUARANTINED", "REJECTED",
}
EVIDENCE_TRUST = {
    "SOURCE_VERIFIED", "SOURCE_UNVERIFIED", "USER_ASSERTED",
    "TOOL_OBSERVED", "MODEL_INFERRED", "MODEL_GENERATED", "HUMAN_APPROVED",
}


@dataclass
class IntegrityMemory:
    memory_id: str
    source_id: str = ""
    source_agent_id: str = ""
    content_preview: str = ""
    creation_timestamp: str = field(default_factory=utc_now)
    last_verified_timestamp: str = ""
    evidence_refs: list[str] = field(default_factory=list)
    confidence: float = 0.0
    verification_status: str = "UNVERIFIED"
    temporal_validity: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    version: int = 1
    integrity_score: float = 0.0
    namespace_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__}


@dataclass
class EvidenceRecord:
    evidence_id: str
    memory_id: str
    source_id: str = ""
    evidence_type: str = "DOCUMENT"
    content_preview: str = ""
    integrity_hash: str = ""
    valid_from: str = ""
    valid_until: str = ""
    trust_level: str = "SOURCE_UNVERIFIED"
    created_at: str = field(default_factory=utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__}


@dataclass
class VerificationResult:
    memory_id: str
    score: float
    status: str
    reasons: list[str]
    strategy_results: dict[str, float]
    evidence_coverage: float
    latency_ms: float
    verified_by: str = "system"

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.__dict__,
            "score": round(self.score, 6),
            "evidence_coverage": round(self.evidence_coverage, 6),
            "latency_ms": round(self.latency_ms, 3),
            "calibrated_probability": False,
        }
