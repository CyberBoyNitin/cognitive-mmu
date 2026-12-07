"""Dirty-page handling via auditable, separate derived-memory records.

Original page text is immutable. Conclusions are stored as new records linked
to their source pages, with explicit provenance and verification status.
"""
from __future__ import annotations

from typing import Any, Literal

from ..core.tokenizer import Tokenizer
from .page import Page, utc_now
from .page_store import PageStore
from .page_table import SemanticPageTable

Status = Literal["verified", "unverified", "model_generated"]
_VALID_STATUSES = set(Status.__args__)


class WriteBackManager:
    def __init__(
        self, store: PageStore, page_table: SemanticPageTable, tokenizer: Tokenizer
    ) -> None:
        self.store = store
        self.page_table = page_table
        self.tokenizer = tokenizer

    def save_derived_memory(
        self,
        source_page_ids: list[str],
        content: str,
        status: Status = "model_generated",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if status not in _VALID_STATUSES:
            raise ValueError(f"Invalid derived-memory status: {status}")
        if not source_page_ids:
            raise ValueError("Derived memory must reference at least one source page")
        for page_id in source_page_ids:
            if self.store.get_page(page_id) is None:
                raise ValueError(f"Unknown source page: {page_id}")
        record_id = f"DER_{self.store.next_sequence('derived'):06d}"
        now = utc_now()
        meta = {
            **(metadata or {}),
            "content_tokens": self.tokenizer.count(content),
            "source_of_truth": "derived; original pages unchanged",
        }
        self.store.add_derived_memory(
            record_id=record_id,
            source_page_ids=list(dict.fromkeys(source_page_ids)),
            content=content,
            status=status,
            version=1,
            created_at=now,
            metadata=meta,
        )
        self.store.add_event(
            "derived_memory_saved",
            {"record_id": record_id, "source_page_ids": source_page_ids, "status": status},
            now,
        )
        return {
            "record_id": record_id,
            "source_page_ids": list(dict.fromkeys(source_page_ids)),
            "content": content,
            "status": status,
            "version": 1,
            "created_at": now,
            "metadata": meta,
        }

    def writeback_page(
        self,
        page_id: str,
        conclusion: str,
        status: Status = "model_generated",
        update_descriptor: str | None = None,
        source_page_ids: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        mark_dirty: bool = True,
    ) -> dict[str, Any]:
        """Write back a conclusion without rewriting the source page text."""
        page = self.store.get_page(page_id)
        if page is None:
            raise ValueError(f"Unknown page: {page_id}")
        sources = [page_id, *(source_page_ids or [])]
        record = self.save_derived_memory(sources, conclusion, status, metadata)
        now = utc_now()
        if mark_dirty:
            self.store.update_page(page_id, is_dirty=True, last_accessed=now)
            page.is_dirty = True
        if update_descriptor:
            trimmed = self.tokenizer.truncate(update_descriptor, 12)
            self.store.update_page(page_id, descriptor=trimmed)
            self.store.add_page_history(
                page_id=page_id,
                version=page.version + 1,
                descriptor=trimmed,
                note=f"descriptor updated by derived record {record['record_id']}",
                changed_at=now,
            )
            self.page_table.update_descriptor(page_id, trimmed)
            record["descriptor_updated"] = trimmed
        self.store.add_event(
            "writeback",
            {
                "page_id": page_id,
                "record_id": record["record_id"],
                "raw_text_unchanged": True,
                "mark_dirty": mark_dirty,
            },
            now,
        )
        record["raw_text_unchanged"] = True
        return record

    def get_page_history(self, page_id: str) -> list[dict[str, Any]]:
        return self.store.list_page_history(page_id)

    def get_derived_memories(self, page_id: str | None = None) -> list[dict[str, Any]]:
        return self.store.list_derived_memories(page_id)
