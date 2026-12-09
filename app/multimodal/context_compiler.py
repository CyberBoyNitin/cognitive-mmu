"""Multimodal context compiler: references only, never raw media payloads."""
from __future__ import annotations

from typing import Any

from ..core.config import Settings
from ..core.tokenizer import Tokenizer
from .cross_modal_retrieval import MultimodalResult
from .evidence_fusion import EvidenceFusion


class MultimodalContextCompiler:
    def __init__(self, tokenizer: Tokenizer, settings: Settings | None = None) -> None:
        self.tokenizer = tokenizer
        self.settings = settings or Settings()

    def compile(
        self,
        question: str,
        results: list[MultimodalResult],
        budget: int | None = None,
        output_reserve: int = 256,
    ) -> dict[str, Any]:
        limit = budget or self.settings.max_l1_tokens
        available = max(0, limit - output_reserve)
        fusion = EvidenceFusion(self.settings)
        report = fusion.build_report(question, results)
        header = "MULTIMODAL EVIDENCE (references only; originals preserved in L3)\n"
        used = self.tokenizer.count(header + "CURRENT GOAL:\n" + question + "\n")
        blocks: list[str] = []
        included: list[str] = []
        for result in results:
            role = fusion.role_for(result)
            stamp = (
                f" t={result.timestamp_start:.2f}-{result.timestamp_end:.2f}s"
                if result.timestamp_start >= 0 else ""
            )
            block = (
                f"[{result.evidence_id}] {role} / {result.modality} / "
                f"{result.representation_type}{stamp}\n"
                f"source_hash={result.source_hash[:12]} reason={result.reason}\n"
                f"{result.content[:600]}\n"
            )
            cost = self.tokenizer.count(block)
            if used + cost > available:
                continue
            blocks.append(block)
            included.append(result.evidence_id)
            used += cost
        text = header + "CURRENT GOAL:\n" + question + "\n" + "".join(blocks)
        return {
            "text": text,
            "tokens": self.tokenizer.count(text),
            "budget": limit,
            "output_reserve": output_reserve,
            "included_evidence": included,
            "excluded_evidence": [r.evidence_id for r in results if r.evidence_id not in included],
            "roles": {k: len(v) for k, v in report["roles"].items()},
            "note": "Media input token costs are backend-specific; only text references are counted.",
        }
