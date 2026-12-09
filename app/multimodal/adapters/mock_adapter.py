"""CPU-only deterministic multimodal adapter (clearly labelled mock)."""
from __future__ import annotations

from typing import Any

from .base import MultimodalAdapter


class MockMultimodalAdapter(MultimodalAdapter):
    name = "mock-multimodal"
    OPERATIONS = {
        "image": {"describe", "ocr", "crop", "embed"},
        "audio": {"segment", "transcribe", "embed"},
        "video": {"frames", "scenes", "summarize", "embed"},
        "document": {"extract_text", "extract_tables"},
        "structured": {"parse"},
    }

    def get_capabilities(self) -> dict[str, Any]:
        return {
            "runtime": self.name,
            "version": "0.6",
            "modalities": sorted(self.OPERATIONS),
            "operations": {k: sorted(v) for k, v in self.OPERATIONS.items()},
            "real_vision_model": False,
            "real_speech_model": False,
            "real_video_understanding": False,
            "note": "Mock extraction is deterministic and labelled unverified; originals are preserved.",
        }

    def supports(self, modality: str, operation: str) -> bool:
        return operation in self.OPERATIONS.get(modality, set())

    def process(self, operation: str, payload: dict[str, Any]) -> dict[str, Any]:
        if not any(operation in ops for ops in self.OPERATIONS.values()):
            return {"supported": False, "reason": "unknown operation"}
        return {
            "supported": True,
            "operation": operation,
            "method": f"mock_{operation}_v1",
            "quality": 0.2,
            "verified": False,
        }
