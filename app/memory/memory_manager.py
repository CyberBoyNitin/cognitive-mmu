"""SemanticMemoryManager: the MMU-style coordinator for L1/L2/L3."""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..core.config import Settings
from ..core.context_manager import ContextManager, ContextSnapshot, PROTECTED_INSTRUCTIONS
from ..core.exceptions import (
    InvalidPageIdError,
    MemoryCapacityError,
    PageNotFoundError,
)
from ..core.tokenizer import Tokenizer
from .adaptive_cache import AdaptiveCache
from .eviction import SemanticEvictionEngine
from .hybrid_retrieval import CrossEncoderReranker, HybridRetrievalV2
from .memory_learning import MemoryLearningEngine
from .memory_protection import MemoryProtection
from .page import PAGE_ID_RE, Page, utc_now
from .page_allocator import IngestResult, PageAllocator
from .page_graph import SemanticPageGraph
from .page_store import PageStore
from .page_table import SemanticPageTable
from .predictive_paging import PredictivePagingEngine
from .provenance import ProvenanceTracker
from .retrieval import RetrievalEngine
from .task_planner import RuleBasedTaskPlanner, TaskRepresentation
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

        # --- v0.2 subsystems (additive; v0.1 objects stay intact) ---------
        self._lock = threading.RLock()
        self.session_id = uuid4().hex[:10]
        self.current_task_id = ""
        self.leases: dict[str, str] = {}
        self.page_graph = SemanticPageGraph(self.store, self.settings)
        self.learning = MemoryLearningEngine(self.store, self.settings)
        self.provenance = ProvenanceTracker(self.store)
        self.hybrid = HybridRetrievalV2(
            self.retrieval,
            settings=self.settings,
            page_graph=self.page_graph,
            reranker=CrossEncoderReranker() if self.settings.enable_cross_encoder else None,
        )
        self.predictor = PredictivePagingEngine(
            self.store, self.settings,
            retriever=self.hybrid, page_graph=self.page_graph, learning=self.learning,
        )
        self.adaptive = AdaptiveCache(
            settings=self.settings, learning=self.learning,
            page_graph=self.page_graph, store=self.store,
        )
        self.adaptive.event_fn = self._event
        self.planner = RuleBasedTaskPlanner()

        self.active: OrderedDict[str, Page] = OrderedDict()
        self.l2: OrderedDict[str, Page] = OrderedDict()
        self.speculative: OrderedDict[str, Page] = OrderedDict()
        self.evicted_pages: set[str] = set()
        self.evidence: dict[str, dict[str, Any]] = {}
        self.promoted_speculative: set[str] = set()
        self.metrics: dict[str, int] = {
            "page_faults_total": 0,
            "page_faults_successful": 0,
            "page_faults_failed": 0,
            "evictions_total": 0,
            "page_loads": 0,
            "cache_hits": 0,
            "predictions": 0,
            "prefetches": 0,
        }
        self.last_context: ContextSnapshot | None = None
        self.last_allocation_report: dict[str, Any] | None = None
        self._restore_page_table()
        from .prefetcher import Prefetcher

        self.prefetcher = Prefetcher(self, self.settings, self.predictor)

    # -- startup / ingestion ------------------------------------------------
    def _restore_page_table(self) -> None:
        pages = self.store.list_pages()
        for page in pages:
            self.page_table.register_page(page)
            if page.is_pinned:
                self.protection.pin(page.page_id)
        self.page_graph.build_from_pages(pages)
        self.retrieval.invalidate()
        for row in self.store.list_evidence():
            self.evidence[row["page_id"]] = row

    def allocate_page(
        self,
        text: str,
        source_name: str = "inline",
        document_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> IngestResult:
        result = self.allocator.ingest_text(text, source_name, document_id, metadata)
        self.retrieval.invalidate()
        edges = self.page_graph.build_from_pages(result.pages)
        self._event(
            "document_ingested",
            {
                "document_id": result.document_id,
                "page_count": len(result.pages),
                "graph_edges": edges,
            },
        )
        return result

    def ingest_file(self, path: Path | str) -> IngestResult:
        result = self.allocator.ingest_file(path)
        self.retrieval.invalidate()
        edges = self.page_graph.build_from_pages(result.pages)
        self._event(
            "document_ingested",
            {
                "document_id": result.document_id,
                "page_count": len(result.pages),
                "graph_edges": edges,
            },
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
        self.learning.record_page_access(
            page.page_id, self.session_id, self.current_task_id, "access"
        )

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
            if page_id in self.promoted_speculative:
                self.promoted_speculative.discard(page_id)
                self.prefetcher.mark_used(
                    page_id, self.current_task_id, self.session_id
                )
                self._update_prediction_outcome(page_id, self.current_task_id, "used")
            return FaultResult(
                page_id=page_id,
                status="already_loaded",
                message="Page already resident in L1",
                page=page,
                slot=list(self.active).index(page_id),
                duration_ms=(time.perf_counter() - start) * 1000,
            )

        evicted_id: str | None = None
        was_speculative = page_id in self.speculative
        try:
            while len(self.active) >= self.settings.max_active_page_slots:
                protected = set(self.protection.pinned_pages()) | set(self.leases)
                if self.settings.enable_adaptive_cache:
                    decision = self.adaptive.select_eviction_candidate(
                        self.get_active_pages(), query=query,
                        protected_ids=protected, dependencies=dependencies,
                    )
                else:
                    decision = self.eviction.select_victim(
                        self.get_active_pages(),
                        query=query,
                        protected_ids=protected,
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
        self.speculative.pop(page_id, None)
        self._touch(page)
        if was_speculative:
            self.adaptive.promote_page(page_id)
            self.prefetcher.mark_used(
                page_id, self.current_task_id, self.session_id
            )
            self._update_prediction_outcome(page_id, self.current_task_id, "used")
        else:
            self.adaptive.admit_page(page, "warm", query=query)
        evidence = self.provenance.record(
            page_id,
            reason="demand" if reason in {"explicit_fetch", "demand"} else reason,
            session_id=self.session_id,
            task_id=self.current_task_id,
        )
        self.evidence[page_id] = evidence.to_dict()
        self._event(
            "PAGE_DEMANDED",
            {
                "page_id": page_id, "session_id": self.session_id,
                "task_id": self.current_task_id, "reason": reason,
                "was_prefetched": was_speculative,
            },
        )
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
        if page.is_pinned or self.protection.is_pinned(page_id) or page_id in self.leases:
            raise MemoryCapacityError(f"Pinned/leased page {page_id} cannot be evicted")
        if page_id in (dependencies or set()):
            raise MemoryCapacityError(
                f"Page {page_id} is a dependency of the running inference call"
            )
        if decision is None:
            if self.settings.enable_adaptive_cache:
                decision = self.adaptive.select_eviction_candidate(
                    [page], query=query, protected_ids=set(self.leases)
                )
            else:
                decision = self.eviction.score(page, query)
            if decision is None:
                return False
            decision.reason = reason
        # Keep the v0.1 eviction event schema intact; v0.2 component details
        # are emitted separately as CACHE_EVICTED.
        from dataclasses import replace

        legacy_decision = replace(
            decision,
            components={
                key: float(decision.components.get(key, 0.0))
                for key in ("recency", "frequency", "relevance", "importance")
            },
        )
        event = self.eviction.record(page, legacy_decision)
        self.metrics["evictions_total"] += 1
        self.evicted_pages.add(page_id)
        self.adaptive.record_eviction(page_id)
        self.adaptive.demote_page(page_id)

        if len(self.l2) < self.settings.max_l2_pages:
            page.residency = "L2"
            self.l2[page_id] = page
        else:
            page.residency = "L3"
        self.page_table.set_residency(page_id, page.residency)
        del self.active[page_id]
        self._event("CACHE_EVICTED", event.to_dict())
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
        protected = set(self.protection.pinned_pages()) | set(self.leases)
        if self.settings.enable_adaptive_cache:
            decision = self.adaptive.select_eviction_candidate(
                self.get_active_pages(), query=query,
                protected_ids=protected, dependencies=dependencies,
            )
        else:
            decision = self.eviction.select_victim(
                self.get_active_pages(), query=query,
                protected_ids=protected, dependencies=dependencies,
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
        if page_id in self.active:
            self.active[page_id].is_pinned = True
        if page_id in self.l2:
            self.l2[page_id].is_pinned = True
        self.adaptive.protected_pages.add(page_id)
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
        self.adaptive.protected_pages.discard(page_id)
        self._event("page_unpinned", {"page_id": page_id})

    # -- context / retrieval / write-back ----------------------------------
    def build_context(
        self,
        goal: str,
        conversation: list[dict[str, str]] | None = None,
        query: str = "",
        instructions: str = PROTECTED_INSTRUCTIONS,
        output_reserve: int = 0,
    ) -> ContextSnapshot:
        self.protection.protect("system_instructions", instructions)
        self.protection.protect("current_user_goal", goal)
        active_pages = self.get_active_pages()
        priorities: dict[str, int] = {}
        for page in active_pages:
            reason = (self.evidence.get(page.page_id) or {}).get("reason", "")
            if page.is_pinned or self.protection.is_pinned(page.page_id):
                priorities[page.page_id] = self.context.priorities["pinned"]
            elif reason == "prefetch":
                priorities[page.page_id] = self.context.priorities["predicted"]
            elif reason == "demand":
                priorities[page.page_id] = self.context.priorities["demand"]
            else:
                priorities[page.page_id] = self.context.priorities["supporting"]
        snapshot = self.context.build(
            goal=goal,
            page_table=self.page_table,
            active_pages=active_pages,
            conversation=conversation,
            query=query,
            instructions=instructions,
            page_priorities=priorities,
            output_reserve=output_reserve,
        )
        self.last_context = snapshot
        self.last_allocation_report = {
            "text": snapshot.allocation_report(),
            "tokens": dict(snapshot.tokens),
            "total": snapshot.total_tokens,
            "budget": snapshot.budget,
        }
        self._event(
            "context_assembly",
            {
                "total_tokens": snapshot.total_tokens,
                "budget": snapshot.budget,
                "system_tokens": snapshot.tokens["system"],
                "page_table_tokens": snapshot.tokens["page_table"],
                "active_page_tokens": snapshot.tokens["active_pages"],
                "demand_page_tokens": snapshot.tokens.get("demand_pages", 0),
                "predicted_page_tokens": snapshot.tokens.get("predicted_pages", 0),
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

    # -- v0.2: predictive paging, graph, cache, provenance ------------------
    def is_page_resident(self, page_id: str) -> bool:
        with self._lock:
            return (
                page_id in self.active or page_id in self.l2
                or page_id in self.speculative
            )

    def get_page_lifecycle(self, page_id: str) -> str:
        """One authoritative lifecycle state, derived from actual residency."""
        with self._lock:
            if self.protection.is_pinned(page_id):
                return "PINNED"
            if page_id in self.active:
                return "ACTIVE"
            if page_id in self.speculative:
                return "PREFETCHED"
            if page_id in self.l2:
                return "WARM"
            if page_id in self.evicted_pages:
                return "EVICTED"
            return "COLD"

    def lease_page(self, page_id: str, task_id: str) -> None:
        with self._lock:
            self.leases[page_id] = task_id

    def release_lease(self, page_id: str) -> None:
        with self._lock:
            self.leases.pop(page_id, None)

    def prefetch_into_l2(
        self, page_id: str, evidence: dict[str, Any]
    ) -> str:
        """Speculative load into L2 only. Never mutates L1 or evicts L1 pages."""
        with self._lock:
            if page_id in self.active or page_id in self.l2 or page_id in self.speculative:
                return "already_present"
            if page_id in self.leases:
                return "leased"
            page = self.store.get_page(page_id)
            if page is None or self.page_table.get_page(page_id) is None:
                return "missing"
            decision = self.adaptive.admit_page(
                page, "speculative",
                prediction_score=float(evidence.get("prediction_score", 0.0)),
            )
            if not decision.admitted:
                return "rejected"
            if len(self.speculative) >= self.settings.max_l2_pages:
                self.release_speculative(next(iter(self.speculative)), "speculative_capacity")
            page.residency = "L2"
            self.speculative[page_id] = page
            self.page_table.set_residency(page_id, "L2")
            record = self.provenance.record(
                page_id, reason="prefetch",
                session_id=str(evidence.get("session_id", self.session_id)),
                task_id=str(evidence.get("task_id", self.current_task_id)),
                prediction_id=str(evidence.get("prediction_id", "")),
            )
            self.evidence[page_id] = record.to_dict()
            self.metrics["prefetches"] += 1
            self._event(
                "PAGE_PROMOTED",
                {
                    "page_id": page_id, "to": "L2", "tier": "speculative",
                    "value": decision.value, "reason": decision.reason,
                },
            )
            return "loaded_l2"

    def promote_prefetched(
        self, page_id: str, task_id: str, session_id: str, prediction_id: str
    ) -> bool:
        """Promote a speculative page into L1 at a safe boundary."""
        with self._lock:
            page = self.speculative.get(page_id)
            if page is None:
                return False
            if page_id in self.leases:
                return False
            used = self.settings.max_l1_tokens - (
                self.last_context.total_tokens if self.last_context else 0
            )
            if used < min(self.settings.max_speculative_l1_tokens, page.token_count):
                self._event(
                    "CACHE_REJECTED",
                    {"page_id": page_id, "reason": "speculative_l1_budget"},
                )
                return False
            dependencies = set(self.leases)
            for _ in range(self.settings.max_active_page_slots + 1):
                if len(self.active) < self.settings.max_active_page_slots:
                    break
                decision = self.adaptive.select_eviction_candidate(
                    [p for p in self.active.values()
                     if p.page_id not in dependencies and p.page_id not in self.speculative],
                    protected_ids=set(self.protection.pinned_pages()) | dependencies,
                    tier="speculative",
                )
                if decision is None:
                    return False
                self.unload_page(decision.page_id, reason="speculative_promotion")
            else:
                return False
            page.residency = "L1"
            self.active[page_id] = page
            self.speculative.pop(page_id, None)
            self.l2.pop(page_id, None)
            self.promoted_speculative.add(page_id)
            self.page_table.set_residency(page_id, "L1")
            self.adaptive.promote_page(page_id)
            self._touch(page)
            self._event(
                "PAGE_PROMOTED",
                {
                    "page_id": page_id, "to": "L1", "reason": "strong_prediction",
                    "task_id": task_id, "session_id": session_id,
                    "prediction_id": prediction_id,
                },
            )
            return True

    def release_speculative(self, page_id: str, reason: str = "unused_speculation") -> bool:
        with self._lock:
            page = self.speculative.pop(page_id, None)
            if page is None:
                return False
            page.residency = "L3"
            self.page_table.set_residency(page_id, "L3")
            self.adaptive.release_page(page_id, reason)
            self.prefetcher.mark_wasted(page_id, reason)
            self._event("PREFETCH_WASTED", {"page_id": page_id, "reason": reason})
            return True

    def reclaim_promoted_speculative(self, keep: set[str] | None = None) -> int:
        """Demote speculative pages that were promoted but never actually used."""
        keep = keep or set()
        reclaimed = 0
        for page_id in list(self.promoted_speculative):
            if page_id in keep:
                continue
            self.promoted_speculative.discard(page_id)
            if page_id in self.active:
                self.unload_page(page_id, reason="unused_speculation")
                self.prefetcher.mark_wasted(page_id, "promoted_but_never_used")
                reclaimed += 1
        return reclaimed

    def release_unused_speculative(self, keep: set[str] | None = None) -> int:
        keep = keep or set()
        return sum(
            self.release_speculative(pid, "task_complete_or_stale")
            for pid in list(self.speculative) if pid not in keep
        )

    def _update_prediction_outcome(self, page_id: str, task_id: str, outcome: str) -> None:
        rows = self.store.list_predictions(task_id=task_id or None, limit=1000)
        if not task_id:
            rows = [
                r for r in self.store.list_predictions(limit=1000)
                if r["page_id"] == page_id
            ]
        for row in rows:
            if row["page_id"] == page_id and row["outcome"] == "pending":
                self.store.update_prediction_outcome(row["id"], outcome)

    def plan_task(self, task: str) -> TaskRepresentation:
        representation = self.planner.plan(task)
        self.current_task_id = representation.task_id
        self._event(
            "TASK_PLANNED",
            {
                "task_id": representation.task_id,
                "session_id": self.session_id,
                "subgoals": [s.to_dict() for s in representation.subgoals],
            },
        )
        return representation

    def hybrid_search(self, query: str, top_k: int = 8, **kwargs: Any):
        return self.hybrid.hybrid_search(query, top_k=top_k, **kwargs)

    def get_source_pages(self, page_ids: list[str] | None = None) -> list[dict[str, Any]]:
        return self.provenance.get_source_pages(page_ids)

    def get_evidence_for_answer(self, answer: str) -> list[dict[str, Any]]:
        return self.provenance.get_evidence_for_answer(answer)

    def get_memory_lineage(self, page_id: str) -> dict[str, Any]:
        return self.provenance.get_memory_lineage(page_id)

    def get_graph_statistics(self) -> dict[str, Any]:
        return self.page_graph.get_graph_statistics()

    def get_learning_statistics(self) -> dict[str, Any]:
        return self.learning.get_learning_statistics()

    def get_cache_statistics(self) -> dict[str, Any]:
        return self.adaptive.get_cache_statistics()

    def get_prefetch_statistics(self) -> dict[str, Any]:
        return self.prefetcher.get_prefetch_statistics()

    def get_attention_capabilities(self) -> dict[str, Any]:
        observer = getattr(self, "attention_observer", None)
        return observer.capabilities().to_dict() if observer else {
            "attention_available": False,
            "attention_backend": "unsupported",
            "note": "No attention observer attached.",
        }

    # -- observability ------------------------------------------------------
    def _event(self, event_type: str, payload: dict[str, Any]) -> None:
        if not self.settings.enable_memory_events:
            return
        enriched = {
            "session_id": self.session_id,
            "task_id": self.current_task_id,
            **payload,
        }
        self.store.add_event(event_type, enriched, utc_now())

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
                "prefetch_mode": self.settings.prefetch_mode,
                "max_prefetch_pages": self.settings.max_prefetch_pages,
                "prediction_threshold": self.settings.prediction_threshold,
            },
            "session_id": self.session_id,
            "current_task_id": self.current_task_id,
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
                "speculative_pages": list(self.speculative),
                "lifecycle": {
                    pid: self.get_page_lifecycle(pid)
                    for pid in set(self.active) | set(self.l2) | set(self.speculative)
                },
            },
            "l3": store_stats,
            "page_graph": self.get_graph_statistics(),
            "cache": self.get_cache_statistics(),
            "prefetch": self.get_prefetch_statistics(),
            "learning": self.get_learning_statistics(),
            "attention": self.get_attention_capabilities(),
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
            "",
            "PREDICTIVE PAGING v0.2",
            f"  Mode: {state['configuration']['prefetch_mode']}",
            f"  Predictions: {state['learning']['predictions_total']}",
            f"  Prefetches completed: {state['learning']['prefetches_completed']}",
            f"  Useful-prefetch precision: {state['learning']['useful_prefetch_precision']:.2f}",
            f"  Speculative pages in L2: {len(state['l2']['speculative_pages'])}",
            f"  Graph edges: {state['page_graph']['edges']}",
            f"  Thrashing events: {state['cache']['thrashing_events']}",
            f"  Attention available: {state['attention']['attention_available']}",
        ]
        if self.last_context:
            lines.extend(["", self.last_context.report()])
        return "\n".join(lines)

    def get_events(self, event_type: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        return self.store.list_events(event_type, limit)
