"""Governed consolidation of cross-modal evidence into memory."""
from __future__ import annotations

from typing import Any

from ..core.config import Settings
from .cross_modal_graph import CrossModalGraph
from .cross_modal_retrieval import MultimodalResult


class MultimodalConsolidation:
    def __init__(
        self,
        graph: CrossModalGraph,
        cognitive: Any = None,
        settings: Settings | None = None,
    ) -> None:
        self.graph = graph
        self.cognitive = cognitive
        self.settings = settings or Settings()
        self.proposals: list[dict[str, Any]] = []

    def propose_multimodal_memory(
        self, question: str, results: list[MultimodalResult]
    ) -> dict[str, Any]:
        source_refs = [r.evidence_id for r in results]
        statement = f"Cross-modal evidence for: {question}"
        proposal = {
            "question": question,
            "statement": statement,
            "source_refs": source_refs,
            "evidence_status": "SOURCE_UNVERIFIED",
            "source_type": "MODEL_INFERRED",
            "approved": False,
        }
        if self.cognitive is not None:
            governance = self.cognitive.governance
            flags = governance.detect_poisoning(
                " ".join(r.content for r in results), "MODEL_INFERRED"
            )
            passed, reason = governance.check_provenance(source_refs, "MODEL_INFERRED")
            proposal.update({"poisoning_flags": flags, "provenance_ok": passed})
            if passed and not flags and len(source_refs) >= 2:
                fact = self.cognitive.semantic.create_fact(
                    subject=question[:120], predicate="supported_by_multimodal_evidence",
                    obj=", ".join(source_refs[:6]), statement=statement,
                    evidence_status="SOURCE_UNVERIFIED", source_type="MODEL_INFERRED",
                    supporting_event_ids=source_refs,
                )
                proposal.update({"approved": True, "fact_id": fact.fact_id,
                                 "lifecycle_state": fact.lifecycle_state})
        self.proposals.append(proposal)
        return proposal

    def create_cross_modal_episode(self, question: str, results: list[MultimodalResult]) -> dict[str, Any]:
        return self.propose_multimodal_memory(question, results)

    def create_evidence_backed_fact(self, question: str, results: list[MultimodalResult]) -> dict[str, Any]:
        return self.propose_multimodal_memory(question, results)

    def validate_multimodal_memory(self, fact_id: str) -> bool:
        if self.cognitive is None:
            return False
        return self.cognitive.promotion.transition(fact_id, "VALIDATED", "multimodal validation")

    def update_multimodal_lineage(self, fact_id: str, evidence_ids: list[str]) -> None:
        for evidence_id in evidence_ids:
            self.graph.add_cross_modal_relationship(
                evidence_id, fact_id, "SUPPORTED_BY", [evidence_id],
                origin="explicit_source_reference", confidence=0.8,
                verification_state="VERIFIED",
            )
