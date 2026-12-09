"""Evidence fusion: roles, contradictions and source-grounded reports."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from ..core.config import Settings
from .cross_modal_retrieval import MultimodalResult

ROLE_BY_REPRESENTATION = {
    "ORIGINAL_MEDIA": "DIRECT_OBSERVATION",
    "IMAGE_CROP": "DIRECT_OBSERVATION",
    "VIDEO_FRAME": "DIRECT_OBSERVATION",
    "VIDEO_SEGMENT": "DIRECT_OBSERVATION",
    "AUDIO_SEGMENT": "DIRECT_OBSERVATION",
    "AUDIO_TRANSCRIPT": "TRANSCRIBED_CONTENT",
    "TRANSCRIPT": "TRANSCRIBED_CONTENT",
    "OCR_TEXT": "DOCUMENT_ASSERTION",
    "STRUCTURED_EXTRACTION": "DOCUMENT_ASSERTION",
    "IMAGE_DESCRIPTION": "UNVERIFIED_DESCRIPTION",
    "DERIVED_SUMMARY": "MODEL_INFERENCE",
    "EMBEDDING": "MODEL_INFERENCE",
}


class EvidenceFusion:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()

    def role_for(self, result: MultimodalResult) -> str:
        return ROLE_BY_REPRESENTATION.get(result.representation_type, "UNVERIFIED_DESCRIPTION")

    def build_report(
        self, question: str, results: list[MultimodalResult]
    ) -> dict[str, Any]:
        if not self.settings.enable_evidence_fusion:
            return {"enabled": False, "results": [r.to_dict() for r in results]}
        by_role: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for result in results:
            by_role[self.role_for(result)].append(
                {
                    "evidence_id": result.evidence_id,
                    "modality": result.modality,
                    "content": result.content,
                    "timestamp_start": result.timestamp_start,
                    "timestamp_end": result.timestamp_end,
                    "source_hash": result.source_hash,
                    "reason": result.reason,
                }
            )
        contradictions = []
        direct = by_role.get("DIRECT_OBSERVATION", [])
        inferred = by_role.get("MODEL_INFERENCE", [])
        if direct and inferred and len({d["content"] for d in direct}) > len(direct) - 1:
            contradictions.append(
                "derived representations present alongside direct observations; "
                "keep roles separate"
            )
        grounded = bool(results)
        return {
            "enabled": True,
            "question": question,
            "roles": dict(by_role),
            "contradictions": contradictions,
            "source_coverage": len({r.source_hash for r in results}),
            "abstain": not grounded,
            "note": "Model inferences are never presented as direct observations.",
        }

    def format_grounded_answer(self, question: str, results: list[MultimodalResult]) -> str:
        report = self.build_report(question, results)
        if report["abstain"]:
            return "Insufficient evidence available; I cannot answer from stored media."
        lines = [f"Question: {question}", "", "Evidence:"]
        for role, items in report["roles"].items():
            for item in items[:4]:
                stamp = (
                    f" [{item['timestamp_start']:.1f}-{item['timestamp_end']:.1f}s]"
                    if item["timestamp_start"] >= 0 else ""
                )
                lines.append(
                    f"- {role} / {item['modality']} / {item['evidence_id']}{stamp}: "
                    f"{item['content'][:220]}"
                )
        lines.extend(
            ["", "Conclusion: grounded in the evidence above; derived descriptions "
                  "are not direct observations."]
        )
        return "\n".join(lines)
