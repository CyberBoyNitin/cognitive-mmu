"""Predictive paging benchmarks v0.2 (real measurements, no fabricated results).

All agents are deterministic mock agents. Accuracy measures whether the
orchestration delivered the right evidence into L1, not LLM reasoning.
"""
from __future__ import annotations

import asyncio
import math
import re
import statistics
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..core.config import Settings
from ..inference.inference_loop import InferenceLoop
from ..inference.mock_model import MockModel
from ..system import CognitiveMMUSystem
from .benchmark import asyncio_run, _active_text
from .metrics import marker_accuracy, precision_recall, summarize
from .synthetic_dataset import (
    SyntheticDataset,
    build_codebase_dataset,
    build_multihop_dataset,
)

_ACTIVE_ID_RE = re.compile(r"=== ACTIVE MEMORY PAGE (\S+) \([^)]*\) ===")


_MODE_ALIASES = {"demand": "disabled", "disabled": "disabled"}


def _settings_for(base: Settings, directory: Path, mode: str, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "db_path": directory / "v2.db",
        "documents_dir": directory / "documents",
        "embedding_enabled": False,
        "prefetch_mode": _MODE_ALIASES.get(mode, mode),
    }
    values.update(overrides)
    return replace(base, **values)


def _ingest(system: CognitiveMMUSystem, dataset: SyntheticDataset) -> dict[str, str]:
    roles: dict[str, str] = {}
    for document in dataset.documents:
        result = system.manager.allocate_page(
            document.content,
            source_name=document.name,
            metadata={"role": document.role},
        )
        if document.role != "noise":
            roles[document.role] = result.pages[0].page_id
    return roles


class ChainAgent:
    """Deterministic mock agent following dataset-defined clue chains."""

    def __init__(self, manager: Any, dataset: SyntheticDataset) -> None:
        self.manager = manager
        self.dataset = dataset
        self.known: set[str] = set(
            re.findall(dataset.initial_extractor, dataset.question)
        )
        self.queries: list[str] = [dataset.query_chain[0]]
        self.used_queries: set[str] = set()
        self.fetched: set[str] = set()

    def responder(self, messages: list[dict[str, str]]) -> str:
        system_text = messages[0]["content"] if messages else ""
        active_ids = set(_ACTIVE_ID_RE.findall(system_text))
        text = _active_text(messages)
        self.fetched |= active_ids
        for pattern in self.dataset.extractors:
            for fact in re.findall(pattern, text):
                if fact not in self.known:
                    self.known.add(fact)
                    self.queries.append(fact)
        if self.dataset.final_marker.lower() in text.lower():
            lines = [
                line.strip()
                for line in text.splitlines()
                if any(m.lower() in line.lower() for m in self.dataset.expected_markers)
            ]
            return " ".join(lines)
        query = next(
            (q for q in reversed(self.queries) if q not in self.used_queries), None
        )
        if query is None:
            return "No further retrieval clue available."
        self.used_queries.add(query)
        results = self.manager.hybrid.hybrid_search(query, top_k=5)
        for result in results:
            if result.page_id not in self.fetched:
                self.fetched.add(result.page_id)
                return f"[[FETCH_PAGE:{result.page_id}]]"
        return f"No unvisited page found for {query}."


def _run_chain(system: CognitiveMMUSystem, dataset: SyntheticDataset) -> tuple[Any, dict[str, str]]:
    roles = _ingest(system, dataset)
    agent = ChainAgent(system.manager, dataset)
    model = MockModel(responder=agent.responder)
    loop = InferenceLoop(system.manager, model, system.settings)
    started = time.perf_counter()
    result = asyncio_run(loop.run(dataset.question))
    result.latency_breakdown_ms["wall"] = (time.perf_counter() - started) * 1000.0
    return result, roles


def benchmark_predictive_modes(base: Settings, modes: list[str] | None = None) -> dict[str, Any]:
    dataset = build_multihop_dataset()
    needed_roles = ["customer", "ledger", "status", "rule"]
    mode_variants = [
        ("demand", "demand", {}),
        ("conservative", "conservative", {}),
        ("aggressive", "aggressive", {}),
        ("conservative_graph", "conservative", {"enable_page_graph": True}),
        ("conservative_coaccess", "conservative", {"enable_coaccess_learning": True}),
    ]
    if modes is not None:
        mode_variants = [
            variant for variant in mode_variants
            if variant[0] in modes or variant[1] in modes
        ] or mode_variants[:1]
    rows: list[dict[str, Any]] = []
    for label, mode, overrides in mode_variants:
        with tempfile.TemporaryDirectory(prefix="cmmu_v2_a_") as temporary:
            settings = _settings_for(base, Path(temporary), mode, **overrides)
            system = CognitiveMMUSystem.create(settings)
            try:
                result, roles = _run_chain(system, dataset)
                needed = {roles[role] for role in needed_roles}
                predictions = result.predictions
                relevant_predicted = {
                    p["page_id"] for p in predictions if p["page_id"] in needed
                }
                learning = system.manager.get_learning_statistics()
                rows.append(
                    {
                        "mode": label,
                        "answer_accuracy": marker_accuracy(
                            dataset.expected_markers, result.answer
                        ),
                        "stop_reason": result.stop_reason,
                        "inference_rounds": result.rounds,
                        "predictions_total": len(predictions),
                        "relevant_pages_predicted": len(relevant_predicted),
                        "relevant_pages_needed": len(needed),
                        "predicted_relevant_recall": (
                            len(relevant_predicted) / len(needed) if needed else 0.0
                        ),
                        "prefetches_completed": learning["prefetches_completed"],
                        "prefetches_used": learning["prefetches_used"],
                        "useful_prefetch_precision": learning["useful_prefetch_precision"],
                        "demand_faults": len(result.page_faults),
                        "fault_success_rate": (
                            sum(1 for f in result.page_faults if f["status"] == "loaded")
                            / len(result.page_faults) if result.page_faults else 0.0
                        ),
                        "retrieval_operations": system.manager.hybrid.calls
                        + sum(1 for _ in result.search_events),
                        "retrieval_latency_ms": system.manager.hybrid.total_latency_ms,
                        "prefetch_latency_ms": result.latency_breakdown_ms.get("prefetch", 0.0),
                        "model_latency_ms": result.latency_breakdown_ms.get("model", 0.0),
                        "task_latency_ms": result.elapsed_ms,
                        "max_l1_tokens": max(result.context_tokens, default=0),
                        "l1_budget": system.settings.max_l1_tokens,
                        "evictions": system.manager.metrics["evictions_total"],
                        "context_allocation": result.context_allocation,
                    }
                )
            finally:
                system.close()
    return {"name": "A_predictive_page_retrieval", "modes": rows}


def benchmark_codebase_investigation(base: Settings, modes: list[str] | None = None) -> dict[str, Any]:
    dataset = build_codebase_dataset()
    selected = modes or ["demand", "conservative", "aggressive"]
    rows: list[dict[str, Any]] = []
    for mode in selected:
        with tempfile.TemporaryDirectory(prefix="cmmu_v2_b_") as temporary:
            system = CognitiveMMUSystem.create(_settings_for(base, Path(temporary), mode))
            try:
                result, roles = _run_chain(system, dataset)
                needed = set(roles.values())
                predicted_needed = {
                    p["page_id"] for p in result.predictions if p["page_id"] in needed
                }
                rows.append(
                    {
                        "mode": mode,
                        "answer_accuracy": marker_accuracy(
                            dataset.expected_markers, result.answer
                        ),
                        "discoveries": len(needed & set(result.memory_state["l1"]["active_pages"])),
                        "relevant_pages_needed": len(needed),
                        "relevant_predicted": len(predicted_needed),
                        "prefetches_used": system.manager.get_learning_statistics()["prefetches_used"],
                        "demand_faults": len(result.page_faults),
                        "task_latency_ms": result.elapsed_ms,
                        "max_l1_tokens": max(result.context_tokens, default=0),
                        "evictions": system.manager.metrics["evictions_total"],
                        "stop_reason": result.stop_reason,
                    }
                )
            finally:
                system.close()
    return {"name": "B_long_horizon_codebase_investigation", "modes": rows}


def benchmark_thrashing(base: Settings) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for adaptive in (True, False):
        with tempfile.TemporaryDirectory(prefix="cmmu_v2_c_") as temporary:
            settings = _settings_for(
                base, Path(temporary), "disabled",
                max_active_page_slots=2, enable_adaptive_cache=adaptive,
                thrashing_cycle_threshold=3,
            )
            system = CognitiveMMUSystem.create(settings)
            try:
                ids = []
                for index in range(4):
                    ids.append(
                        system.manager.allocate_page(
                            f"topic_{index} alpha beta gamma\n" * 60,
                            source_name=f"thrash_{index}.txt",
                        ).pages[0].page_id
                    )
                # Three cycling pages with two slots forces real load/evict cycles.
                pattern = [ids[index % 3] for index in range(12)]
                for page_id in pattern:
                    system.manager.fetch_page(page_id, query="alpha beta")
                cache = system.manager.get_cache_statistics()
                state = system.manager.get_memory_state()
                rows.append(
                    {
                        "adaptive_cache": adaptive,
                        "demand_faults": state["page_faults"]["total"],
                        "cache_hits": state["cache_hits"],
                        "evictions": state["evictions"]["total"],
                        "thrashing_events": cache["thrashing_events"],
                        "cooldown_active": cache["cooldown_active"],
                        "speculative_rejections": cache["rejected"],
                        "l2_cached_pages": state["l2"]["cached_pages"],
                        "source_pages_intact": all(
                            system.manager.get_page(pid) is not None for pid in ids
                        ),
                    }
                )
            finally:
                system.close()
    return {"name": "C_memory_thrashing", "configurations": rows}


def benchmark_retrieval_quality(base: Settings) -> dict[str, Any]:
    dataset = build_multihop_dataset()
    with tempfile.TemporaryDirectory(prefix="cmmu_v2_d_") as temporary:
        system = CognitiveMMUSystem.create(
            _settings_for(base, Path(temporary), "disabled")
        )
        try:
            roles = _ingest(system, dataset)
            query_to_role = {
                "CUST-8842": "customer", "LEDGER-17": "ledger",
                "TXN-5591": "status", "POL-7": "rule",
            }
            rows: list[dict[str, Any]] = []
            for k in (1, 3, 5):
                precisions: list[float] = []
                recalls: list[float] = []
                mrrs: list[float] = []
                ndcgs: list[float] = []
                for query, role in query_to_role.items():
                    expected = roles[role]
                    results = system.manager.hybrid.hybrid_search(query, top_k=k)
                    retrieved = [r.page_id for r in results]
                    precision, recall = precision_recall([expected], retrieved)
                    precisions.append(precision)
                    recalls.append(recall)
                    rank = retrieved.index(expected) + 1 if expected in retrieved else None
                    mrrs.append(1.0 / rank if rank else 0.0)
                    dcg = sum(
                        1.0 / math.log2(index + 2)
                        for index, pid in enumerate(retrieved) if pid == expected
                    )
                    ndcgs.append(dcg)
                rows.append(
                    {
                        "k": k,
                        "precision_at_k": summarize(precisions)["mean"],
                        "recall_at_k": summarize(recalls)["mean"],
                        "mrr": summarize(mrrs)["mean"],
                        "ndcg": summarize(ndcgs)["mean"],
                        "ground_truth_queries": len(query_to_role),
                    }
                )
            return {
                "name": "D_retrieval_quality",
                "method": "rrf_hybrid",
                "labels": rows,
                "graph_statistics": system.manager.get_graph_statistics(),
            }
        finally:
            system.close()


def benchmark_context_performance(
    base: Settings, trials: int = 2, modes: list[str] | None = None
) -> dict[str, Any]:
    dataset = build_multihop_dataset()
    selected = modes or ["demand", "conservative", "aggressive"]
    rows: list[dict[str, Any]] = []
    for mode in selected:
        trials_data: list[dict[str, Any]] = []
        for _ in range(trials):
            with tempfile.TemporaryDirectory(prefix="cmmu_v2_e_") as temporary:
                system = CognitiveMMUSystem.create(
                    _settings_for(base, Path(temporary), mode)
                )
                try:
                    result, _ = _run_chain(system, dataset)
                    trials_data.append(
                        {
                            "answer_accuracy": marker_accuracy(
                                dataset.expected_markers, result.answer
                            ),
                            "total_input_tokens": sum(result.context_tokens),
                            "max_active_tokens": max(result.context_tokens, default=0),
                            "retrieval_ms": system.manager.hybrid.total_latency_ms,
                            "prefetch_ms": result.latency_breakdown_ms.get("prefetch", 0.0),
                            "model_ms": result.latency_breakdown_ms.get("model", 0.0),
                            "end_to_end_ms": result.elapsed_ms,
                            "page_faults": len(result.page_faults),
                        }
                    )
                finally:
                    system.close()
        summary = {
            "mode": mode,
            "trials": trials,
            "answer_accuracy": summarize([t["answer_accuracy"] for t in trials_data])["mean"],
            "total_input_tokens": summarize([t["total_input_tokens"] for t in trials_data]),
            "max_active_tokens": summarize([t["max_active_tokens"] for t in trials_data])["max"],
            "retrieval_ms": summarize([t["retrieval_ms"] for t in trials_data]),
            "prefetch_ms": summarize([t["prefetch_ms"] for t in trials_data]),
            "model_ms": summarize([t["model_ms"] for t in trials_data]),
            "end_to_end_ms": summarize([t["end_to_end_ms"] for t in trials_data]),
            "page_faults": summarize([t["page_faults"] for t in trials_data])["mean"],
            "trials_data": trials_data,
        }
        rows.append(summary)
    return {"name": "E_context_and_performance", "modes": rows}


def build_markdown_report(result: dict[str, Any]) -> str:
    lines = [
        "# Cognitive MMU v0.2 — Predictive Benchmark Report",
        "",
        f"Generated: {result['metadata']['generated_at']}",
        f"Methodology: {result['metadata']['methodology']}",
        "",
        "These are deterministic mock-agent trajectories. Accuracy measures evidence "
        "delivery, not LLM reasoning. No speedup is claimed.",
        "",
    ]
    for benchmark in result["benchmarks"]:
        lines.extend([f"## {benchmark['name']}", ""])
        if "modes" in benchmark:
            lines.append(
                "| mode | accuracy | predictions | prefetch used | demand faults | max L1 | task ms |"
            )
            lines.append("|---|---|---|---|---|---|---|")
            for row in benchmark["modes"]:
                lines.append(
                    f"| {row['mode']} | {row.get('answer_accuracy', 0):.2f} | "
                    f"{row.get('predictions_total', row.get('relevant_predicted', 0))} | "
                    f"{row.get('prefetches_used', 0)} | {row.get('demand_faults', 0)} | "
                    f"{row.get('max_l1_tokens', 0)} | {row.get('task_latency_ms', 0):.1f} |"
                )
        elif "configurations" in benchmark:
            for row in benchmark["configurations"]:
                lines.append(
                    f"- adaptive={row['adaptive_cache']}: evictions={row['evictions']}, "
                    f"thrashing={row['thrashing_events']}, hits={row['cache_hits']}"
                )
        elif "labels" in benchmark:
            for row in benchmark["labels"]:
                lines.append(
                    f"- k={row['k']}: P={row['precision_at_k']:.2f}, "
                    f"R={row['recall_at_k']:.2f}, MRR={row['mrr']:.2f}, "
                    f"nDCG={row['ndcg']:.2f}"
                )
        lines.append("")
    return "\n".join(lines)


def run_v2_benchmarks(settings: Settings | None = None, modes: str = "all") -> dict[str, Any]:
    base = settings or Settings.from_env()
    start = time.time()
    selected = None if modes == "all" else [modes]
    benchmarks = [
        benchmark_predictive_modes(base, selected),
        benchmark_codebase_investigation(base, selected),
        benchmark_thrashing(base),
        benchmark_retrieval_quality(base),
        benchmark_context_performance(base, modes=selected),
    ]
    result = {
        "metadata": {
            "product": "Cognitive MMU v0.2",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(start)),
            "modes_requested": modes,
            "settings": {
                "max_l1_tokens": base.max_l1_tokens,
                "page_size": base.page_size,
                "max_active_page_slots": base.max_active_page_slots,
                "prediction_threshold": base.prediction_threshold,
                "tokenizer_backend": base.tokenizer_backend,
            },
            "methodology": (
                "Deterministic mock agents; no LLM calls. Metrics measured from "
                "runtime state. No speedups inferred from token counts."
            ),
        },
        "benchmarks": benchmarks,
    }
    result["metadata"]["wall_clock_seconds"] = round(time.time() - start, 3)
    result["report_markdown"] = build_markdown_report(result)
    return result
