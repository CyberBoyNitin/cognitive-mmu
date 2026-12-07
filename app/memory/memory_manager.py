"""SemanticMemoryManager: the MMU-style coordinator for L1/L2/L3."""
from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..core.config import Settings
from ..core.context_manager import ContextManager, ContextSnapshot, PROTECTED_INSTRUCTIONS
from ..core.exceptions import (
    InvalidPageIdError,
    MemoryCapacityError,
    PageNotFoundError,
)
from ..core.tokenizer import Tokenizer
from .eviction import SemanticEvictionEngine
from .memory_protection import MemoryProtection
from .page import PAGE_ID_RE, Page, utc_now
from .page_allocator import IngestResult, PageAllocator
from .page_store import PageStore
from .page_table import SemanticPageTable
from .retrieval import RetrievalEngine
from .writeback import WriteBackManager


@dataclass
class FaultResult:
    page_id: str
    status: str
    message: str = ""
    page: Page | None = None
    evicted_page_id: str | None = None
    slot: int | None = None
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "status": self.status,
            "message": self.message,
            "slot": self.slot,
            "evicted_page_id": self.evicted_page_id,
            "duration_ms": round(self.duration_ms, 3),
        }


class SemanticMemoryManager:
    """Maintains residency, protection, fault handling and write-back."""

    def __init__(
        self,
        settings: Settings | None = None,
        store: PageStore | None = None,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.settings.ensure_directories()
        self.tokenizer = tokenizer or Tokenizer(
            self.settings.tokenizer_backend, self.settings.tokenizer_model
        )
        self.store = store or PageStore(self.settings.db_path)
        self.page_table = SemanticPageTable(self.tokenizer)
        self.protection = MemoryProtection()
        self.retrieval = RetrievalEngine(
            self.store,
            self.page_table,
            embedding_enabled=self.settings.embedding_enabled,
            embedding_model=self.settings.embedding_model,
        )
        embed_fn = None
        if self.settings.embedding_enabled and self.retrieval.provider is not None:
            if self.retrieval.provider.available:
                embed_fn = self.retrieval.provider.embed
        self.allocator = PageAllocator(
            store=self.store,
            page_table=self.page_table,
            tokenizer=self.tokenizer,
            page_size=self.settings.page_size,
            embed_fn=embed_fn,
        )
        self.eviction = SemanticEvictionEngine(self.settings, self.page_table)
        self.writeback = WriteBackManager(self.store, self.page_table, self.tokenizer)
        self.context = ContextManager(
            tokenizer=self.tokenizer,
            max_tokens=self.settings.max_l1_tokens,
            page_table_budget=self.settings.page_table_token_budget,
            conversation_budget=self.settings.page_table_token_budget,
            serialization_overhead=self.settings.serialization_overhead_tokens,
        )

        self.active: OrderedDict[str, Page] = OrderedDict()
        self.l2: OrderedDict[str, Page] = OrderedDict()
        self.metrics: dict[str, int] = {
            "page_faults_total": 0,
            "page_faults_successful": 0,
            "page_faults_failed": 0,
            "evictions_total": 0,
            "page_loads": 0,
            "cache_hits": 0,
        }
        self.last_context: ContextSnapshot | None = None
        self._restore_page_table()

    # -- startup / ingestion ------------------------------------------------
    def _restore_page_table(self) -> None:
        for page in self.store.list_pages():
            self.page_table.register_page(page)
            if page.is_pinned:
                self.protection.pin(page.page_id)
        self.retrieval.invalidate()

    def allocate_page(
        self,
        text: str,
        source_name: str = "inline",
        document_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> IngestResult:
        result = self.allocator.ingest_text(text, source_name, document_id, metadata)
        self.retrieval.invalidate()
        self._event(
            "document_ingested",
            {"document_id": result.document_id, "page_count": len(result.pages)},
        )
        return result

    def ingest_file(self, path: Path | str) -> IngestResult:
        result = self.allocator.ingest_file(path)
        self.retrieval.invalidate()
        self._event(
            "document_ingested",
            {"document_id": result.document_id, "page_count": len(result.pages)},
        )
        return result

    # -- page access --------------------------------------------------------
    def get_page(self, page_id: str) -> Page | None:
        return self.store.get_page(page_id)

    def list_pages(self) -> list[Page]:
        return self.store.list_pages()

    def list_documents(self) -> list[dict[str, Any]]:
        return self.store.list_documents()

    def get_active_pages(self) -> list[Page]:
        return list(self.active.values())

    def _touch(self, page: Page) -> None:
        page.access_count += 1
        page.last_accessed = utc_now()
        self.store.update_page(
            page.page_id,
            access_count=page.access_count,
            last_accessed=page.last_accessed,
        )
        self.page_table.mark_accessed(page.page_id)

    @staticmethod
    def validate_page_id(page_id: str) -> None:
        if not PAGE_ID_RE.match(page_id or ""):
            raise InvalidPageIdError(
                f"Malformed page id {page_id!r}; expected PAGE_NNNNNN"
            )

    def load_page(
        self,
        page_id: str,
        query: str = "",
        reason: str = "explicit_fetch",
        dependencies: set[str] | None = None,
        record_fault: bool = True,
    ) -> FaultResult:
        """Load a page into L1, evicting an eligible page if required."""
        start = time.perf_counter()
        dependencies = dependencies or set()
        if record_fault:
            self.metrics["page_faults_total"] += 1
        try:
            self.validate_page_id(page_id)
        except InvalidPageIdError as exc:
            return self._fault_failure(page_id, "invalid_page_id", str(exc), start, record_fault)

        entry = self.page_table.get_page(page_id)
        page = self.store.get_page(page_id)
        if entry is None or page is None:
            return self._fault_failure(
                page_id, "page_not_found", f"Page {page_id} is not registered", start, record_fault
            )

        if page_id in self.active:
            self.metrics["cache_hits"] += 1
            self._touch(page)
            return FaultResult(
                page_id=page_id,
                status="already_loaded",
                message="Page already resident in L1",
                page=page,
                slot=list(self.active).index(page_id),
                duration_ms=(time.perf_counter() - start) * 1000,
            )

        evicted_id: str | None = None
        try:
            while len(self.active) >= self.settings.max_active_page_slots:
                decision = self.eviction.select_victim(
                    self.get_active_pages(),
                    query=query,
                    protected_ids=set(self.protection.pinned_pages()),
                    dependencies=dependencies,
                )
                if decision is None:
                    raise MemoryCapacityError(
                        "No evictable L1 page: all slots are pinned or in use by the "
                        "current inference call"
                    )
                victim = self.active[decision.page_id]
                self.unload_page(
                    victim.page_id, reason="memory_pressure", query=query,
                    dependencies=dependencies, decision=decision,
                )
                evicted_id = victim.page_id
        except MemoryCapacityError as exc:
            return self._fault_failure(page_id, "capacity_error", str(exc), start, record_fault)

        page.residency = "L1"
        self.active[page_id] = page
        self.page_table.set_residency(page_id, "L1")
        self.l2.pop(page_id, None)
        self._touch(page)
        self.metrics["page_loads"] += 1
        if record_fault:
            self.metrics["page_faults_successful"] += 1
        slot = list(self.active).index(page_id)
        duration = (time.perf_counter() - start) * 1000
        self._event(
            "page_fault",
            {
                "requested_page": page_id,
                "source_residency": entry.residency,
                "destination": "L1",
                "slot": slot,
                "evicted_page": evicted_id,
                "status": "loaded",
                "reason": reason,
                "duration_ms": round(duration, 3),
            },
        )
        return FaultResult(
            page_id=page_id,
            status="loaded",
            message="Page fault resolved; page resident in L1",
            page=page,
            evicted_page_id=evicted_id,
            slot=slot,
            duration_ms=duration,
        )

    def _fault_failure(
        self, page_id: str, status: str, message: str, start: float, record_fault: bool
    ) -> FaultResult:
        if record_fault:
            self.metrics["page_faults_failed"] += 1
        duration = (time.perf_counter() - start) * 1000
        self._event(
            "page_fault",
            {
                "requested_page": page_id,
                "status": status,
                "destination": None,
                "message": message,
                "duration_ms": round(duration, 3),
            },
        )
        return FaultResult(
            page_id=page_id, status=status, message=message, duration_ms=duration
        )

    def fetch_page(
        self, page_id: str, query: str = "", dependencies: set[str] | None = None
    ) -> FaultResult:
        """Public page-fault entry point. Never raises for a bad page id."""
        return self.load_page(
            page_id, query=query, reason="explicit_fetch", dependencies=dependencies
        )

    def unload_page(
        self,
        page_id: str,
        reason: str = "explicit_unload",
        query: str = "",
        dependencies: set[str] | None = None,
        decision: Any = None,
    ) -> bool:
        page = self.active.get(page_id)
        if page is None:
            return False
        if page.is_pinned or self.protection.is_pinned(page_id):
            raise MemoryCapacityError(f"Pinned page {page_id} cannot be evicted")
        if page_id in (dependencies or set()):
            raise MemoryCapacityError(
                f"Page {page_id} is a dependency of the running inference call"
            )
        if decision is None:
            decision = self.eviction.score(page, query)
            decision.reason = reason
        event = self.eviction.record(page, decision)
        self.metrics["evictions_total"] += 1

        if len(self.l2) < self.settings.max_l2_pages:
            page.residency = "L2"
            self.l2[page_id] = page
        else:
            page.residency = "L3"
        self.page_table.set_residency(page_id, page.residency)
        del self.active[page_id]
        self._event("eviction", event.to_dict())
        return True

    def evict_page(
        self,
        page_id: str | None = None,
        query: str = "",
        dependencies: set[str] | None = None,
    ) -> bool:
        """Evict a specific page or select the lowest-priority eligible page."""
        if page_id is not None:
            return self.unload_page(page_id, reason="manual", query=query, dependencies=dependencies)
        decision = self.eviction.select_victim(
            self.get_active_pages(),
            query=query,
            protected_ids=set(self.protection.pinned_pages()),
            dependencies=dependencies,
        )
        if decision is None:
            return False
        return self.unload_page(
            decision.page_id, reason="memory_pressure", query=query,
            dependencies=dependencies, decision=decision,
        )

    # -- protection ---------------------------------------------------------
    def pin_page(self, page_id: str) -> None:
        page = self.store.get_page(page_id)
        if page is None:
            raise PageNotFoundError(f"Unknown page: {page_id}")
        was_pinned = self.protection.is_pinned(page_id)
        self.protection.pin(page_id)
        try:
            self.protection.validate_capacity(self.settings.max_active_page_slots)
        except MemoryCapacityError:
            if not was_pinned:
                self.protection.unpin(page_id)
            raise
        self.store.update_page(page_id, is_pinned=True)
        self.page_table.set_pinned(page_id, True)
        page.is_pinned = True
        if page_id in self.active or page_id in self.l2:
            self.active[page_id].is_pinned = page_id in self.active
        self._event("page_pinned", {"page_id": page_id})

    def unpin_page(self, page_id: str) -> None:
        self.protection.unpin(page_id)
        page = self.store.get_page(page_id)
        if page:
            self.store.update_page(page_id, is_pinned=False)
            page.is_pinned = False
        self.page_table.set_pinned(page_id, False)
        for cache in (self.active, self.l2):
            if page_id in cache:
                cache[page_id].is_pinned = False
        self._event("page_unpinned", {"page_id": page_id})

    # -- context / retrieval / write-back ----------------------------------
    def build_context(
        self,
        goal: str,
        conversation: list[dict[str, str]] | None = None,
        query: str = "",
        instructions: str = PROTECTED_INSTRUCTIONS,
    ) -> ContextSnapshot:
        self.protection.protect("system_instructions", instructions)
        self.protection.protect("current_user_goal", goal)
        snapshot = self.context.build(
            goal=goal,
            page_table=self.page_table,
            active_pages=self.get_active_pages(),
            conversation=conversation,
            query=query,
            instructions=instructions,
        )
        self.last_context = snapshot
        self._event(
            "context_assembly",
            {
                "total_tokens": snapshot.total_tokens,
                "budget": snapshot.budget,
                "system_tokens": snapshot.tokens["system"],
                "page_table_tokens": snapshot.tokens["page_table"],
                "active_page_tokens": snapshot.tokens["active_pages"],
                "conversation_tokens": snapshot.tokens["conversation"],
                "remaining": snapshot.remaining,
                "included_pages": snapshot.included_page_ids,
            },
        )
        return snapshot

    def search_pages(self, query: str, top_k: int = 8):
        return self.retrieval.search_pages(query, top_k)

    def search_by_descriptor(self, query: str, top_k: int = 8):
        return self.retrieval.search_by_descriptor(query, top_k)

    def search_by_document(self, document_id: str):
        return self.retrieval.search_by_document(document_id)

    def writeback_page(self, page_id: str, conclusion: str, **kwargs: Any) -> dict[str, Any]:
        return self.writeback.writeback_page(page_id, conclusion, **kwargs)

    # -- observability ------------------------------------------------------
    def _event(self, event_type: str, payload: dict[str, Any]) -> None:
        self.store.add_event(event_type, payload, utc_now())

    def get_memory_state(self) -> dict[str, Any]:
        store_stats = self.store.stats()
        return {
            "timestamp": utc_now(),
            "tokenizer": self.tokenizer.info(),
            "configuration": {
                "max_l1_tokens": self.settings.max_l1_tokens,
                "page_size": self.settings.page_size,
                "max_active_page_slots": self.settings.max_active_page_slots,
                "max_l2_pages": self.settings.max_l2_pages,
            },
            "l1": {
                "capacity_tokens": self.settings.max_l1_tokens,
                "used_tokens": self.last_context.total_tokens if self.last_context else 0,
                "available_tokens": self.last_context.remaining if self.last_context else self.settings.max_l1_tokens,
                "used_slots": len(self.active),
                "active_pages": [p.page_id for p in self.get_active_pages()],
            },
            "l2": {
                "cached_pages": len(self.l2),
                "page_ids": list(self.l2),
            },
            "l3": store_stats,
            "page_faults": {
                "total": self.metrics["page_faults_total"],
                "successful": self.metrics["page_faults_successful"],
                "failed": self.metrics["page_faults_failed"],
            },
            "evictions": {
                "total": self.metrics["evictions_total"],
                "recent": [e.to_dict() for e in self.eviction.events[-10:]],
            },
            "cache_hits": self.metrics["cache_hits"],
            "page_loads": self.metrics["page_loads"],
            "protection": self.protection.status(),
            "retrieval": self.retrieval.info(),
            "derived_memories": len(self.writeback.get_derived_memories()),
            "last_context": (
                {
                    "total_tokens": self.last_context.total_tokens,
                    "tokens": self.last_context.tokens,
                    "included_pages": self.last_context.included_page_ids,
                }
                if self.last_context
                else None
            ),
        }

    def format_status(self) -> str:
        state = self.get_memory_state()
        lines = [
            "COGNITIVE MMU STATUS",
            "",
            "L1 WORKING CONTEXT",
            f"  Capacity: {state['l1']['capacity_tokens']} tokens",
            f"  Used: {state['l1']['used_tokens']} tokens",
            f"  Available: {state['l1']['available_tokens']} tokens",
            "",
            "ACTIVE PAGES",
            *[f"  {pid}" for pid in state["l1"]["active_pages"] or ["(none)"]],
            "",
            "L2 HOT MEMORY",
            f"  Cached pages: {state['l2']['cached_pages']}",
            "",
            "L3 PERSISTENT STORAGE",
            f"  Total documents: {state['l3']['total_documents']}",
            f"  Total pages: {state['l3']['total_pages']}",
            f"  Total source tokens: {state['l3']['total_source_tokens']:,}",
            "",
            "PAGE FAULTS",
            f"  Total: {state['page_faults']['total']}",
            f"  Successful: {state['page_faults']['successful']}",
            f"  Failed: {state['page_faults']['failed']}",
            "",
            "EVICTIONS",
            f"  Total: {state['evictions']['total']}",
        ]
        if self.last_context:
            lines.extend(["", self.last_context.report()])
        return "\n".join(lines)

    def get_events(self, event_type: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        return self.store.list_events(event_type, limit)
