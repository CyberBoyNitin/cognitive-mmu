"""Explicit page-fault + predictive prefetch inference orchestration.

State changes happen only at generation boundaries: before a model call or
after it returns. A speculative worker may populate L2 in the background, but
L1 promotion and context assembly are serialized at those boundaries. This is
a fresh model call with a modified context, not a resumed KV cache.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from ..memory.memory_manager import FaultResult, SemanticMemoryManager
from ..memory.page import PAGE_ID_RE
from ..memory.task_planner import TaskRepresentation
from .model_interface import ChatModel
from .prompt_builder import PromptBuilder


@dataclass
class InferenceResult:
    answer: str
    success: bool
    stop_reason: str
    rounds: int
    page_faults: list[dict[str, Any]] = field(default_factory=list)
    fault_events: list[dict[str, Any]] = field(default_factory=list)
    context_tokens: list[int] = field(default_factory=list)
    max_l1_tokens: int = 0
    elapsed_ms: float = 0.0
    memory_state: dict[str, Any] = field(default_factory=dict)
    # v0.2 additions
    session_id: str = ""
    task_id: str = ""
    predictions: list[dict[str, Any]] = field(default_factory=list)
    prefetch_statistics: dict[str, Any] = field(default_factory=dict)
    search_events: list[dict[str, Any]] = field(default_factory=list)
    latency_breakdown_ms: dict[str, float] = field(default_factory=dict)
    context_allocation: dict[str, Any] = field(default_factory=dict)
    source_pages: list[dict[str, Any]] = field(default_factory=list)
    execution_results: list[dict[str, Any]] = field(default_factory=list)
    kv_prefetch_outcomes: list[dict[str, Any]] = field(default_factory=list)
    cognitive_result: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "success": self.success,
            "stop_reason": self.stop_reason,
            "rounds": self.rounds,
            "page_faults": self.page_faults,
            "fault_events": self.fault_events,
            "context_tokens": self.context_tokens,
            "max_l1_tokens": self.max_l1_tokens,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "memory_state": self.memory_state,
            "session_id": self.session_id,
            "task_id": self.task_id,
            "predictions": self.predictions,
            "prefetch_statistics": self.prefetch_statistics,
            "search_events": self.search_events,
            "latency_breakdown_ms": {
                k: round(v, 3) for k, v in self.latency_breakdown_ms.items()
            },
            "context_allocation": self.context_allocation,
            "source_pages": self.source_pages,
            "execution_results": self.execution_results,
            "kv_prefetch_outcomes": self.kv_prefetch_outcomes,
            "cognitive_result": self.cognitive_result,
        }


class InferenceLoop:
    def __init__(
        self,
        manager: SemanticMemoryManager,
        model: ChatModel,
        settings: Any = None,
        prompt_builder: PromptBuilder | None = None,
        planner: Any = None,
        prefetcher: Any = None,
        attention_observer: Any = None,
        session_id: str | None = None,
        cache_runner: Any = None,
        cognitive_controller: Any = None,
    ) -> None:
        self.manager = manager
        self.model = model
        self.settings = settings or manager.settings
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.planner = planner or manager.planner
        self.prefetcher = prefetcher or manager.prefetcher
        self.attention = attention_observer
        self.cache_runner = cache_runner
        self.cognitive = cognitive_controller
        self.session_id = session_id or manager.session_id
        if self.attention is not None:
            manager.attention_observer = self.attention
            self.attention.event_fn = manager._event
        self.task_version = 0
        self.previous_task_id = ""

    async def run(
        self,
        task: str,
        conversation: list[dict[str, str]] | None = None,
        source_grounded: bool | None = None,
        prefetch: bool = True,
    ) -> InferenceResult:
        start = time.perf_counter()
        self.task_version += 1
        manager = self.manager
        if self.previous_task_id:
            manager.predictor.cancel_stale(self.previous_task_id)
            self.prefetcher.cancel_prefetch(task_id=self.previous_task_id)

        parsed_task = self.prompt_builder.parse_control_tokens(task)
        goal = parsed_task.clean_text or task
        representation: TaskRepresentation = self.planner.plan(goal)
        representation.search_intents = list(parsed_task.search_queries)
        manager.current_task_id = representation.task_id
        self.previous_task_id = representation.task_id
        manager.leases.clear()
        if self.cognitive is not None:
            self.cognitive.bind_session(self.session_id, representation.task_id)
            self.cognitive.ingest_event("TASK_STARTED", goal)
            self.cognitive.ingest_event("USER_MESSAGE", goal)

        prediction_started = time.perf_counter()
        predictions: list[dict[str, Any]] = []
        prefetch_ms = 0.0
        prefetch_rounds = 0
        search_queries = list(parsed_task.search_queries)
        candidates: list[Any] = []
        kv_prefetch_outcomes: list[dict[str, Any]] = []
        if prefetch and self.prefetcher.mode != "disabled":
            candidates = self.prefetcher.predict_next_pages(
                representation,
                manager.active.keys(),
                session_id=self.session_id,
                search_queries=search_queries,
            )
            predictions = [p.to_dict() for p in candidates]
            if candidates:
                await self.prefetcher.schedule_prefetch(
                    candidates, representation.task_id, self.session_id
                )
                await self.prefetcher.drain()
                prefetch_rounds += 1
        if (
            candidates
            and self.cache_runner is not None
            and self.settings.kv_prefetch_enabled
            and self.settings.kv_prefetch_mode != "disabled"
        ):
            # Semantic predictions drive exact-materialization KV restoration.
            kv_prefetch_outcomes = await self.cache_runner.kv.prefetch_caches(
                [p.page_id for p in candidates],
                active_manifest=None,
                benefit_by_page={p.page_id: p.prediction_score for p in candidates},
            )
        prefetch_ms += (time.perf_counter() - prediction_started) * 1000.0

        history: list[dict[str, str]] = list(conversation or [])
        faults: list[dict[str, Any]] = []
        fault_events: list[dict[str, Any]] = []
        context_tokens: list[int] = []
        request_counts: dict[str, int] = {}
        dependencies: set[str] = set()
        last_clean = ""
        stop_reason = "max_rounds"
        success = False
        search_events: list[dict[str, Any]] = []
        model_ms = 0.0
        retrieval_ms = 0.0
        allocation: dict[str, Any] = {}
        execution_results: list[dict[str, Any]] = []
        kv_prefill_ms = 0.0
        kv_lookup_ms = 0.0

        for round_number in range(1, self.settings.max_inference_rounds + 1):
            # SAFE BOUNDARY: no generation is in flight while context is assembled.
            snapshot = manager.build_context(
                goal=goal, conversation=history, query=goal,
                instructions=self.prompt_builder.system_instructions(),
            )
            allocation = manager.last_allocation_report or {}
            context_tokens.append(snapshot.total_tokens)
            if self.cache_runner is not None:
                execution = await self.cache_runner.prepare(
                    self.prompt_builder.build_messages(snapshot),
                    snapshot.included_page_ids,
                    self.session_id,
                    representation.task_id,
                    next_token_ids=self.cache_runner.tokenizer.encode(goal)[:4],
                )
                execution_results.append(execution.to_dict())
                kv_prefill_ms += execution.prefill_latency_ms
                kv_lookup_ms += execution.lookup_latency_ms
            model_started = time.perf_counter()
            response = await self.model.chat(
                self.prompt_builder.build_messages(snapshot),
                max_tokens=self.settings.page_size * 2,
                temperature=0.0,
            )
            model_ms += (time.perf_counter() - model_started) * 1000.0
            parsed = self.prompt_builder.parse_control_tokens(response.content)
            last_clean = parsed.clean_text
            if self.cognitive is not None and parsed.clean_text:
                self.cognitive.ingest_event(
                    "ASSISTANT_RESPONSE", parsed.clean_text[:2000]
                )
            if parsed.clean_text:
                history.append({"role": "assistant", "content": parsed.clean_text})

            if self.attention is not None:
                self.attention.observe(
                    self.prompt_builder.build_messages(snapshot),
                    generated_text=response.content,
                    generation_step=round_number,
                )

            if not parsed.has_requests:
                success = True
                stop_reason = "final"
                break

            if parsed.malformed_count:
                fault_events.append(
                    {"status": "malformed_control_sequence", "count": parsed.malformed_count}
                )
                history.append(
                    self.prompt_builder.fault_feedback(
                        "UNKNOWN", "malformed_control_sequence",
                        "Use [[FETCH_PAGE:PAGE_ID]] or [[SEARCH_MEMORY:keywords]]",
                    )
                )

            for query in parsed.search_queries:
                started = time.perf_counter()
                try:
                    results = manager.hybrid.hybrid_search(query, top_k=6)
                except Exception as exc:
                    results = []
                    manager._event(
                        "MEMORY_SEARCH_FAILED", {"query": query, "error": str(exc)}
                    )
                retrieval_ms += (time.perf_counter() - started) * 1000.0
                search_events.append(
                    {
                        "query": query,
                        "results": [r.to_dict() for r in results],
                        "latency_ms": round((time.perf_counter() - started) * 1000.0, 3),
                    }
                )
                history.append(self.prompt_builder.search_feedback(query, results))
                search_queries.append(query)
                manager._event(
                    "MEMORY_SEARCH",
                    {"query": query, "task_id": representation.task_id,
                     "result_count": len(results)},
                )
            # One additional prediction round after a search, then stop speculating.
            if parsed.search_queries and prefetch_rounds < 2 and prefetch:
                candidates = self.prefetcher.predict_next_pages(
                    representation, manager.active.keys(),
                    session_id=self.session_id, search_queries=search_queries,
                )
                predictions.extend(p.to_dict() for p in candidates)
                if candidates:
                    await self.prefetcher.schedule_prefetch(
                        candidates, representation.task_id, self.session_id
                    )
                    await self.prefetcher.drain()
                prefetch_rounds += 1

            for raw_id in parsed.requests:
                if len(faults) >= self.settings.max_page_faults:
                    stop_reason = "page_fault_limit"
                    break
                page_id = raw_id.strip()
                request_counts[page_id] = request_counts.get(page_id, 0) + 1
                if not PAGE_ID_RE.match(page_id):
                    fault_events.append({"page_id": page_id, "status": "invalid_page_id"})
                    history.append(
                        self.prompt_builder.fault_feedback(
                            page_id, "invalid_page_id", "Expected PAGE_NNNNNN"
                        )
                    )
                    continue
                if request_counts[page_id] > self.settings.max_duplicate_fetches:
                    fault_events.append(
                        {"page_id": page_id, "status": "duplicate_fetch_rejected"}
                    )
                    history.append(
                        self.prompt_builder.fault_feedback(
                            page_id, "duplicate_fetch_rejected", "Repeated request"
                        )
                    )
                    continue
                if page_id in dependencies:
                    fault_events.append({"page_id": page_id, "status": "already_loaded"})
                    history.append(
                        self.prompt_builder.fault_feedback(page_id, "already_loaded")
                    )
                    continue

                manager.lease_page(page_id, representation.task_id)
                try:
                    result: FaultResult = manager.fetch_page(
                        page_id, query=goal, dependencies=set(dependencies)
                    )
                finally:
                    manager.release_lease(page_id)
                faults.append(result.to_dict())
                fault_events.append(result.to_dict())
                if result.status == "loaded":
                    dependencies.add(page_id)
                    history.append(
                        self.prompt_builder.fault_feedback(
                            page_id, "loaded", f"slot {result.slot}"
                        )
                    )
                else:
                    history.append(
                        self.prompt_builder.fault_feedback(
                            page_id, result.status, result.message or result.status
                        )
                    )
            if stop_reason == "page_fault_limit":
                break
        else:
            stop_reason = "max_rounds"

        # Release speculative pages that were never used; keep demand pages.
        reclaimed = manager.reclaim_promoted_speculative(keep=dependencies)
        reclaimed += manager.release_unused_speculative(keep=set(manager.active))
        if reclaimed:
            manager._event(
                "SPECULATIVE_MEMORY_RECLAIMED",
                {"count": reclaimed, "task_id": representation.task_id},
            )

        grounded = (
            self.settings.source_grounded_answers
            if source_grounded is None else source_grounded
        )
        source_pages: list[dict[str, Any]] = []
        if grounded:
            source_pages = manager.get_evidence_for_answer(last_clean)
            if source_pages:
                last_clean += "\nSources: " + ", ".join(
                    e["page_id"] for e in source_pages
                )

        answer = last_clean or "No final answer produced; the task hit an inference limit."
        if stop_reason != "final":
            answer += f"\n[inference stopped: {stop_reason}]"

        cognitive_result: dict[str, Any] = {}
        if self.cognitive is not None:
            self.cognitive.ingest_event(
                "TASK_COMPLETED" if success else "TASK_FAILED",
                answer[:2000],
                metadata={"stop_reason": stop_reason, "rounds": len(context_tokens)},
            )
            episode = self.cognitive.record_experience(
                objective=goal, outcome=stop_reason, success=success,
                lessons="; ".join(
                    f"{f['page_id']}: {f['status']}"
                    for f in faults if f["status"] == "loaded"
                ),
            )
            candidates = (
                self.cognitive.consolidate_memory(representation.task_id)
                if self.settings.consolidation_on_task_completion else []
            )
            cognitive_result = {
                "episode_id": episode.get("episode_id") if episode else "",
                "consolidation_candidates": candidates,
            }

        elapsed = (time.perf_counter() - start) * 1000.0
        return InferenceResult(
            answer=answer,
            success=success,
            stop_reason=stop_reason,
            rounds=min(len(context_tokens), self.settings.max_inference_rounds),
            page_faults=faults,
            fault_events=fault_events,
            context_tokens=context_tokens,
            max_l1_tokens=self.settings.max_l1_tokens,
            elapsed_ms=elapsed,
            memory_state=manager.get_memory_state(),
            session_id=self.session_id,
            task_id=representation.task_id,
            predictions=predictions,
            prefetch_statistics=self.prefetcher.get_prefetch_statistics(),
            search_events=search_events,
            latency_breakdown_ms={
                "model": model_ms, "retrieval": retrieval_ms,
                "prefetch": prefetch_ms, "kv_prefill": kv_prefill_ms,
                "kv_lookup": kv_lookup_ms, "total": elapsed,
            },
            context_allocation=allocation,
            source_pages=source_pages,
            execution_results=execution_results,
            kv_prefetch_outcomes=kv_prefetch_outcomes,
            cognitive_result=cognitive_result,
        )
