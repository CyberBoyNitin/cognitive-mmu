"""Semantic page table: virtual-address directory with compact rendering."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..core.tokenizer import Tokenizer
from .page import Page, utc_now

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]*|\d+")


@dataclass
class PageTableEntry:
    page_id: str
    virtual_address: str
    descriptor: str
    document_id: str
    page_index: int
    residency: str = "L3"
    is_pinned: bool = False
    access_count: int = 0
    last_accessed: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "virtual_address": self.virtual_address,
            "descriptor": self.descriptor,
            "document_id": self.document_id,
            "page_index": self.page_index,
            "residency": self.residency,
            "is_pinned": self.is_pinned,
            "access_count": self.access_count,
            "last_accessed": self.last_accessed,
        }


class SemanticPageTable:
    """Maps virtual addresses to page metadata (never to raw content itself)."""

    def __init__(self, tokenizer: Tokenizer | None = None) -> None:
        self._entries: dict[str, PageTableEntry] = {}
        self._by_va: dict[str, str] = {}
        self.tokenizer = tokenizer

    def register_page(self, page: Page) -> PageTableEntry:
        entry = PageTableEntry(
            page_id=page.page_id,
            virtual_address=page.virtual_address,
            descriptor=page.descriptor,
            document_id=page.document_id,
            page_index=page.page_index,
            residency=page.residency,
            is_pinned=page.is_pinned,
            access_count=page.access_count,
            last_accessed=page.last_accessed,
        )
        self._entries[page.page_id] = entry
        self._by_va[page.virtual_address] = page.page_id
        return entry

    def get_page(self, page_id: str) -> PageTableEntry | None:
        return self._entries.get(page_id)

    def get_by_virtual_address(self, virtual_address: str) -> PageTableEntry | None:
        page_id = self._by_va.get(virtual_address)
        return self._entries.get(page_id) if page_id else None

    def remove_page(self, page_id: str) -> bool:
        entry = self._entries.pop(page_id, None)
        if entry:
            self._by_va.pop(entry.virtual_address, None)
        return entry is not None

    def update_descriptor(self, page_id: str, descriptor: str) -> bool:
        entry = self._entries.get(page_id)
        if not entry:
            return False
        entry.descriptor = descriptor
        return True

    def mark_accessed(self, page_id: str) -> None:
        entry = self._entries.get(page_id)
        if entry:
            entry.access_count += 1
            entry.last_accessed = utc_now()

    def get_residency(self, page_id: str) -> str | None:
        entry = self._entries.get(page_id)
        return entry.residency if entry else None

    def set_residency(self, page_id: str, residency: str) -> None:
        entry = self._entries.get(page_id)
        if entry:
            entry.residency = residency

    def set_pinned(self, page_id: str, pinned: bool) -> None:
        entry = self._entries.get(page_id)
        if entry:
            entry.is_pinned = pinned

    def list_pages(
        self, residency: str | None = None, limit: int | None = None
    ) -> list[PageTableEntry]:
        entries = list(self._entries.values())
        if residency:
            entries = [e for e in entries if e.residency == residency]
        entries.sort(key=lambda e: (e.document_id, e.page_index, e.page_id))
        return entries[:limit] if limit is not None else entries

    def search_descriptors(self, query: str, top_k: int = 8) -> list[tuple[PageTableEntry, float]]:
        """Cheap lexical rank over descriptors used for compact page-table views."""
        terms = {t.lower() for t in _TOKEN_RE.findall(query)}
        scored: list[tuple[PageTableEntry, float]] = []
        for entry in self._entries.values():
            words = [w.lower() for w in _TOKEN_RE.findall(entry.descriptor)]
            if not words:
                continue
            overlap = sum(1 for w in words if w in terms)
            score = overlap / (len(words) ** 0.5)
            if score > 0:
                scored.append((entry, score))
        scored.sort(key=lambda pair: (-pair[1], pair[0].page_id))
        return scored[:top_k]

    def render(
        self,
        query: str = "",
        max_tokens: int = 512,
        active_ids: set[str] | None = None,
    ) -> tuple[str, int, list[str]]:
        """Return a compact, budgeted page-table rendering.

        Relevant pages (and currently active pages) are shown first. The full
        table is *never* dumped into the context.
        """
        if max_tokens <= 0 or not self._entries:
            return "(page table empty)\n", 0, []
        active_ids = active_ids or set()
        order = {entry.page_id: idx for idx, (entry, _) in enumerate(self.search_descriptors(query, top_k=len(self._entries)))}
        entries = sorted(
            self._entries.values(),
            key=lambda e: (
                0 if e.residency == "L1" else 1 if e.residency == "L2" else 2,
                0 if e.page_id in active_ids else 1,
                order.get(e.page_id, 10**6),
                e.page_id,
            ),
        )
        header = "SEMANTIC PAGE TABLE (descriptors only; not page content)\n"
        lines: list[str] = []
        total = 0
        for entry in entries:
            flags = " PINNED" if entry.is_pinned else ""
            line = (
                f"{entry.virtual_address} {entry.page_id} | {entry.descriptor} "
                f"| {entry.residency}{flags}\n"
            )
            cost = self.tokenizer.count(line) if self.tokenizer else len(line.split())
            if total + cost > max_tokens:
                break
            lines.append(line)
            total += cost
        omitted = len(entries) - len(lines)
        footer = ""
        if omitted > 0:
            footer = f"... {omitted} more pages omitted (compact view)\n"
            cost = self.tokenizer.count(footer) if self.tokenizer else len(footer.split())
            if total + cost > max_tokens:
                footer = ""
            else:
                total += cost
        text = header + "".join(lines) + footer
        return text, total, [e.page_id for e in entries[: len(lines)]]

    def to_dict(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self.list_pages()]
