"""Evidence and lineage tracking for source-grounded answers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .page import utc_now
from .page_store import PageStore


@dataclass
class PageEvidence:
    page_id: str
    document_id: str
    page_index: int
    reason: str
    retrieved_at: str
    source_version: int
    session_id: str
    task_id: str
    prediction_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "document_id": self.document_id,
            "page_index": self.page_index,
            "reason": self.reason,
            "retrieved_at": self.retrieved_at,
            "source_version": self.source_version,
            "session_id": self.session_id,
            "task_id": self.task_id,
            "prediction_id": self.prediction_id,
        }


class ProvenanceTracker:
    def __init__(self, store: PageStore) -> None:
        self.store = store

    def record(
        self,
        page_id: str,
        reason: str,
        session_id: str,
        task_id: str,
        prediction_id: str = "",
    ) -> PageEvidence:
        page = self.store.get_page(page_id)
        if page is None:
            raise ValueError(f"Unknown page: {page_id}")
        evidence = PageEvidence(
            page_id=page_id,
            document_id=page.document_id,
            page_index=page.page_index,
            reason=reason,
            retrieved_at=utc_now(),
            source_version=page.version,
            session_id=session_id,
            task_id=task_id,
            prediction_id=prediction_id,
        )
        self.store.save_evidence(evidence.to_dict())
        return evidence

    def get_source_pages(self, page_ids: list[str] | None = None) -> list[dict[str, Any]]:
        rows = self.store.list_evidence()
        if page_ids is not None:
            wanted = set(page_ids)
            rows = [row for row in rows if row["page_id"] in wanted]
        return rows

    def get_evidence_for_answer(
        self, answer: str, page_ids: list[str] | None = None
    ) -> list[dict[str, Any]]:
        """Evidence for pages actually referenced by a source-grounded answer."""
        rows = self.get_source_pages(page_ids)
        return [
            row for row in rows
            if row["page_id"] in answer or row["document_id"] in answer
        ]

    def get_memory_lineage(self, page_id: str) -> dict[str, Any]:
        page = self.store.get_page(page_id)
        if page is None:
            raise ValueError(f"Unknown page: {page_id}")
        evidence = [e for e in self.store.list_evidence() if e["page_id"] == page_id]
        return {
            "page": page.summary(),
            "evidence": evidence,
            "derived_memories": self.store.list_derived_memories(page_id),
            "descriptor_history": self.store.list_page_history(page_id),
            "relationships": self.store.list_relationships(source_page_id=page_id)
            + self.store.list_relationships(target_page_id=page_id),
            "source_text_immutable": True,
        }
