"""Reproducible synthetic benchmarks with real, machine-readable measurements.

All trajectories use the deterministic MockModel. Answer accuracy therefore
measures whether the orchestration delivered the right evidence to the model,
not the reasoning quality of a real LLM. No speedups are inferred.
"""
from __future__ import annotations

import hashlib
import re
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..core.config import Settings
from ..inference.inference_loop import InferenceLoop
from ..inference.mock_model import MockModel
from ..memory.memory_manager import SemanticMemoryManager
from ..system import CognitiveMMUSystem
from .metrics import Timed, marker_accuracy, precision_recall, summarize
from .synthetic_dataset import (
    SyntheticDataset,
    build_constraint_dataset,
    build_multihop_dataset,
)

_ACTIVE_RE = re.compile(
    r"=== ACTIVE MEMORY PAGE (\S+) \([^)]*\) ===\n(.*?)=== END \1 ===", re.S
)
_EXTRACTORS = [r"CUST-\d+", r"LEDGER-\d+", r"TXN-\d+", r"POL-\d+"]


def _temporary_settings(base: Settings, directory: Path) -> Settings:
    return replace(
        base,
        db_path=directory / "cognitive_mmu.db",
        documents_dir=directory / "documents",
        embedding_enabled=False,
    )


def _ingest(system: CognitiveMMUSystem, dataset: SyntheticDataset) -> dict[str, str]:
    role_to_page: dict[str, str] = {}
    for document in dataset.documents:
        result = system.manager.allocate_page(
            document.content, source_name=document.name,
            metadata={"role": document.role},
        )
        if document.role != "noise":
            role_to_page[document.role] = result.pages[0].page_id
    return role_to_page


def _active_text(messages: list[dict[str, str]]) -> str:
    system_text = messages[0]["content"] if messages else ""
    return "\n".join(match.group(2) for match in _ACTIVE_RE.finditer(system_text))


class MultiHopAgent:
    """Deterministic mock agent that follows the clue chain using retrieval."""

    def __init__(self, manager: SemanticMemoryManager, dataset: SyntheticDataset) -> None:
        self.manager = manager
        self.dataset = dataset
        self.known: set[str] = set(re.findall(r"CUST-\d+", dataset.question))
        self.queries: list[str] = [dataset.query_chain[0]]
        self.used_queries: set[str] = set()
        self.fetched: list[str] = []
        self.answer_source_pages: set[str] = set()

    def responder(self, messages: list[dict[str, str]]) -> str:
        text = _active_text(messages)
        self.answer_source_pages.update(
            m.group(1) for m in _ACTIVE_RE.finditer(messages[0]["content"])
        )
        for pattern in _EXTRACTORS:
            for fact in re.findall(pattern, text):
                if fact not in self.known:
                    self.known.add(fact)
                    self.queries.append(fact)
        if "manual compliance approval" in text.lower():
            evidence = [
                line.strip()
                for line in text.splitlines()
                if any(m.lower() in line.lower() for m in self.dataset.expected_markers)
            ]
            return " ".join(evidence)
        query = next(
            (q for q in reversed(self.queries) if q not in self.used_queries), None
        )
        if query is None:
            return "No further retrieval clue available."
        self.used_queries.add(query)
        results = self.manager.search_pages(query, top_k=5)
        for result in results:
            if result.page_id not in self.fetched:
                self.fetched.append(result.page_id)
                return f"[[FETCH_PAGE:{result.page_id}]]"
        return f"No unvisited page found for {query}."


def benchmark_multihop(base_settings: Settings) -> dict[str, Any]:
    dataset = build_multihop_dataset()
    with tempfile.TemporaryDirectory(prefix="cmmu_bench_a_") as temporary:
        system = CognitiveMMUSystem.create(_temporary_settings(base_settings, Path(temporary)))
        try:
            role_to_page = _ingest(system, dataset)
            store_stats = system.store.stats()
            agent = MultiHopAgent(system.manager, dataset)
            model = MockModel(responder=agent.responder)
            loop = InferenceLoop(system.manager, model, system.settings)

            timer = Timed()
            result = asyncio_run(loop.run(dataset.question))
            elapsed_ms = timer.ms

            # Retrieval quality for each clue, measured against the known source page.
            query_to_role = {
                "CUST-8842": "customer",
                "LEDGER-17": "ledger",
                "TXN-5591": "status",
                "POL-7": "rule",
            }
            precisions: list[float] = []
            recalls: list[float] = []
            retrieval_rows: list[dict[str, Any]] = []
            for query, role in query_to_role.items():
                results = system.manager.search_pages(query, top_k=5)
                expected_id = role_to_page[role]
                precision, recall = precision_recall(
                    [expected_id], [r.page_id for r in results]
                )
                precisions.append(precision)
                recalls.append(recall)
                retrieval_rows.append(
                    {
                        "query": query,
                        "expected_page_id": expected_id,
                        "retrieved": [r.to_dict() for r in results],
                        "precision_at_5": precision,
                        "recall": recall,
                    }
                )

            # Baselines: token counts and assembly time, no LLM calls.
            full_context_tokens = system.tokenizer.count(
                "\n".join(p.raw_text for p in system.manager.list_pages())
            )
            baseline_timer = Timed()
            baseline_pages = system.manager.search_pages(dataset.question, top_k=4)
            baseline_text = "\n".join(
                system.manager.get_page(r.page_id).raw_text for r in baseline_pages
            )
            baseline_tokens = system.tokenizer.count(baseline_text)
            baseline_ms = baseline_timer.ms

            return {
                "name": "A_multi_hop_memory_retrieval",
                "dataset": dataset.to_dict(),
                "measurements": {
                    "answer_accuracy": marker_accuracy(
                        dataset.expected_markers, result.answer
                    ),
                    "expected_markers": dataset.expected_markers,
                    "answer": result.answer,
                    "retrieval_precision_at_5": summarize(precisions)["mean"],
                    "retrieval_recall": summarize(recalls)["mean"],
                    "retrieval_rows": retrieval_rows,
                    "total_source_corpus_tokens": store_stats["total_source_tokens"],
                    "l1_tokens_per_request": result.context_tokens,
                    "max_l1_tokens": max(result.context_tokens, default=0),
                    "l1_budget": system.settings.max_l1_tokens,
                    "page_faults": len(result.page_faults),
                    "page_fault_success_rate": (
                        sum(1 for f in result.page_faults if f["status"] == "loaded")
                        / len(result.page_faults)
                        if result.page_faults else 0.0
                    ),
                    "cache_hit_rate": (
                        system.manager.metrics["cache_hits"]
                        / max(1, system.manager.metrics["page_faults_total"])
                    ),
                    "evictions": system.manager.metrics["evictions_total"],
                    "loaded_pages": system.manager.metrics["page_loads"],
                    "average_retrieval_latency_ms": system.manager.retrieval.last_latency_ms,
                    "end_to_end_latency_ms": elapsed_ms,
                    "inference_rounds": result.rounds,
                    "stop_reason": result.stop_reason,
                    "success": result.success,
                },
                "baselines": {
                    "full_context": {
                        "corpus_tokens": full_context_tokens,
                        "fits_in_l1": full_context_tokens + 500 <= system.settings.max_l1_tokens,
                        "note": "Token count only; no LLM call performed.",
                    },
                    "conventional_retrieval_top_4": {
                        "tokens": baseline_tokens,
                        "assembly_latency_ms": baseline_ms,
                        "note": "Top-4 pages injected directly; no LLM call performed.",
                    },
                    "cognitive_mmu": {
                        "max_tokens": max(result.context_tokens, default=0),
                        "end_to_end_latency_ms": elapsed_ms,
                        "note": "Same questions; deterministic mock agent.",
                    },
                },
            }
        finally:
            system.close()


def benchmark_context_budget(base_settings: Settings) -> dict[str, Any]:
    dataset = build_multihop_dataset(seed=17, noise_documents=30)
    with tempfile.TemporaryDirectory(prefix="cmmu_bench_b_") as temporary:
        system = CognitiveMMUSystem.create(_temporary_settings(base_settings, Path(temporary)))
        try:
            _ingest(system, dataset)
            store_stats = system.store.stats()
            goal = dataset.question
            snapshot = system.manager.build_context(goal=goal, query=goal)
            first = system.manager.search_pages("TXN-5591", top_k=1)[0]
            second = system.manager.search_pages("LEDGER-17", top_k=3)
            second_page = next(
                r.page_id for r in second if r.page_id != first.page_id
            )
            first_result = system.manager.fetch_page(first.page_id, query=goal)
            second_result = system.manager.fetch_page(second_page, query=goal)
            before = system.manager.get_page(first.page_id)
            before_hash = hashlib.sha256(before.raw_text.encode("utf-8")).hexdigest()
            evicted = system.manager.evict_page(first.page_id)
            after = system.manager.get_page(first.page_id)
            after_hash = hashlib.sha256(after.raw_text.encode("utf-8")).hexdigest()
            final_snapshot = system.manager.build_context(goal=goal, query=goal)
            state = system.manager.get_memory_state()
            return {
                "name": "B_context_budget_stress",
                "measurements": {
                    "corpus_tokens": store_stats["total_source_tokens"],
                    "corpus_exceeds_budget": (
                        store_stats["total_source_tokens"] > system.settings.max_l1_tokens
                    ),
                    "initial_l1_tokens": snapshot.total_tokens,
                    "final_l1_tokens": final_snapshot.total_tokens,
                    "l1_budget": system.settings.max_l1_tokens,
                    "l1_never_exceeds_budget": (
                        snapshot.total_tokens <= system.settings.max_l1_tokens
                        and final_snapshot.total_tokens <= system.settings.max_l1_tokens
                    ),
                    "page_faults": state["page_faults"],
                    "first_fetch_status": first_result.status,
                    "second_fetch_status": second_result.status,
                    "eviction_performed": evicted,
                    "evicted_page_still_in_l3": after is not None,
                    "source_content_unchanged": before_hash == after_hash,
                    "evictions": state["evictions"]["total"],
                    "remaining_l3_pages": system.store.stats()["total_pages"],
                },
            }
        finally:
            system.close()


def benchmark_constraint_retention(base_settings: Settings) -> dict[str, Any]:
    dataset = build_constraint_dataset()
    with tempfile.TemporaryDirectory(prefix="cmmu_bench_c_") as temporary:
        system = CognitiveMMUSystem.create(_temporary_settings(base_settings, Path(temporary)))
        try:
            role_to_page = _ingest(system, dataset)
            pinned_id = role_to_page["constraint"]
            system.manager.pin_page(pinned_id)
            pinned_result = system.manager.fetch_page(pinned_id, query=dataset.question)
            other_pages = [
                p.page_id for p in system.manager.list_pages() if p.page_id != pinned_id
            ][:2]
            model = MockModel(
                responses=[
                    f"[[FETCH_PAGE:{pid}]]" for pid in other_pages
                ] + ["Answer: AUD-91 is required."] * 6
            )
            loop = InferenceLoop(system.manager, model, system.settings)
            turns = []
            timer = Timed()
            for index in range(3):
                result = asyncio_run(
                    loop.run(f"Turn {index + 1}: {dataset.question}")
                )
                state = system.manager.get_memory_state()
                evicted_ids = [
                    event["page_id"] for event in state["evictions"]["recent"]
                ]
                turns.append(
                    {
                        "turn": index + 1,
                        "success": result.success,
                        "pinned_page_still_active": (
                            pinned_id in state["l1"]["active_pages"]
                        ),
                        "pinned_page_never_evicted": pinned_id not in evicted_ids,
                        "protected_blocks_intact": state["protection"][
                            "protected_blocks_intact"
                        ],
                        "max_context_tokens": max(result.context_tokens, default=0),
                    }
                )
            state = system.manager.get_memory_state()
            return {
                "name": "C_long_horizon_constraint_retention",
                "measurements": {
                    "pinned_page_id": pinned_id,
                    "pinned_fetch_status": pinned_result.status,
                    "turns": turns,
                    "all_pinned_pages_retained": all(
                        t["pinned_page_still_active"]
                        and t["pinned_page_never_evicted"]
                        and t["protected_blocks_intact"]
                        for t in turns
                    ),
                    "total_evictions": state["evictions"]["total"],
                    "end_to_end_latency_ms": timer.ms,
                    "caveat": (
                        "Page retention is verified mechanically; this does not "
                        "establish behavioral compliance of a real LLM."
                    ),
                },
            }
        finally:
            system.close()


def asyncio_run(coroutine: Any) -> Any:
    """Small helper so benchmarks can run from sync CLI/tests."""
    import asyncio

    return asyncio.run(coroutine)


def run_all_benchmarks(settings: Settings | None = None) -> dict[str, Any]:
    base = settings or Settings.from_env()
    start = time.time()
    results = {
        "metadata": {
            "product": "Cognitive MMU v0.1",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(start)),
            "settings": {
                "max_l1_tokens": base.max_l1_tokens,
                "page_size": base.page_size,
                "max_active_page_slots": base.max_active_page_slots,
                "tokenizer_backend": base.tokenizer_backend,
                "embeddings_enabled": base.embedding_enabled,
            },
            "methodology": (
                "Deterministic MockModel trajectories; no real LLM calls. "
                "Metrics are measured from runtime state, not estimated."
            ),
        },
        "benchmarks": [
            benchmark_multihop(base),
            benchmark_context_budget(base),
            benchmark_constraint_retention(base),
        ],
    }
    results["metadata"]["wall_clock_seconds"] = round(time.time() - start, 3)
    return results
