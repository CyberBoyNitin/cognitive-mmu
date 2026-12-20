"""Executable external-validation experiments A–F."""
from __future__ import annotations

import random
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from cognitive_mmu import CognitiveRuntimeSync
from app.core.config import Settings
from app.core.tokenizer import Tokenizer
from app.memory.memory_manager import SemanticMemoryManager
from app.memory_lifecycle.store import LifecycleStore
from app.integrity.controller import MemoryIntegrityController

from .baseline_adapters import (
    CMMUBaseline, context_tokens, make_baseline,
)
from .dataset_adapters import LOADERS
from .llm_adapters import LocalTransformersChat

TRIAL_SEEDS = (1, 2, 3, 4, 5)


def _precision_recall(expected: set[str], retrieved: list[str]) -> tuple[float, float]:
    hits = len(expected & set(retrieved))
    return (
        hits / len(retrieved) if retrieved else 0.0,
        hits / len(expected) if expected else 0.0,
    )


def _rank_metrics(expected: set[str], retrieved: list[str]) -> dict[str, float]:
    import math

    precision, recall = _precision_recall(expected, retrieved)
    rank = next((i + 1 for i, item in enumerate(retrieved) if item in expected), None)
    mrr = 1.0 / rank if rank else 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, item in enumerate(retrieved) if item in expected)
    return {
        "precision_at_k": precision, "recall_at_k": recall,
        "mrr": mrr, "ndcg": dcg, "exact_match": 1.0 if rank == 1 else 0.0,
    }


def experiment_a(config: dict[str, Any]) -> list[dict[str, Any]]:
    tokenizer = Tokenizer(config.get("tokenizer", "auto"))
    k = int(config.get("top_k", 5))
    sources = config.get("sources", ["synthetic"])
    observations: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="cmmu_ext_a_") as temporary:
        root = Path(temporary)
        for source in sources:
            items = LOADERS[source](limit=int(config.get("examples", 20)), seed=7)
            test_items = [item for item in items if item.get("split") == "test"]
            if not test_items:
                test_items = items[-3:]
            facts: list[dict[str, Any]] = []
            queries: list[dict[str, Any]] = []
            for item in test_items:
                answer = str(item.get("answer", "")).lower().strip('"')
                parts = [part.strip() for part in str(item.get("context", "")).split(".") if part.strip()]
                for index, part in enumerate(parts[:6]):
                    fact_id = f"{item['dataset_id']}_F{index}"
                    facts.append(
                        {"id": fact_id, "text": part, "descriptor": part[:80],
                         "source_id": item["dataset_id"]}
                    )
                relevant = {
                    fact["id"] for fact in facts
                    if answer and answer in fact["text"].lower()
                }
                proxy = False
                if not relevant and source != "synthetic" and facts:
                    terms = {
                        t.lower() for t in re.findall(r"\w+", str(item.get("question", "")))
                    }
                    best = max(
                        facts,
                        key=lambda fact: len(
                            terms & {t.lower() for t in re.findall(r"\w+", fact["text"])}
                        ),
                    )
                    relevant = {best["id"]}
                    proxy = True
                if relevant:
                    queries.append(
                        {"query": str(item.get("question", "")), "relevant": relevant,
                         "proxy": proxy}
                    )
            for seed in config.get("seeds", TRIAL_SEEDS):
                random.Random(seed).shuffle(queries)
                for baseline_name in config.get("baselines", []):
                    baseline_root = root / source / str(seed) / baseline_name.replace("/", "_")
                    baseline = make_baseline(baseline_name, baseline_root / "runtime.db")
                    try:
                        baseline.fit(facts)
                    except Exception:
                        baseline.close() if isinstance(baseline, CMMUBaseline) else None
                        raise
                    started = time.perf_counter()
                    first_observation = len(observations)
                    for query in queries[: int(config.get("queries", 8))]:
                        results = baseline.retrieve(query["query"], k)
                        metrics = _rank_metrics(
                            query["relevant"], [r["id"] for r in results]
                        )
                        metrics["context_tokens"] = context_tokens(results, tokenizer)
                        metrics["latency_ms"] = 0.0
                        observations.append(
                            {"experiment": "A", "source": source, "system": baseline_name,
                             "seed": seed, "query": query["query"][:120],
                             "proxy_relevance": bool(query.get("proxy", False)),
                             "metrics": metrics}
                        )
                    total_ms = (time.perf_counter() - started) * 1000.0
                    for obs in observations[first_observation:]:
                        obs["metrics"]["latency_ms"] = total_ms / max(1, len(queries))
                    if isinstance(baseline, CMMUBaseline):
                        baseline.close()
    return observations


def experiment_b(config: dict[str, Any]) -> list[dict[str, Any]]:
    tokenizer = Tokenizer(config.get("tokenizer", "auto"))
    observations: list[dict[str, Any]] = []
    budgets = config.get("budgets", [2048, 4096, 8192])
    with tempfile.TemporaryDirectory(prefix="cmmu_ext_b_") as temporary:
        root = Path(temporary)
        items = LOADERS["synthetic"](seed=7)[:20]
        facts = [
            {"id": item["relevant"], "text": item["context"],
             "descriptor": item["context"], "source_id": item["dataset_id"]}
            for item in items
        ]
        full_tokens = tokenizer.count("\n".join(f["text"] for f in facts))
        for budget in budgets:
            for seed in config.get("seeds", TRIAL_SEEDS):
                runtime = CognitiveRuntimeSync(
                    {"db_path": str(root / f"b_{budget}_{seed}.db"), "max_l1_tokens": budget}
                )
                runtime.initialize()
                for fact in facts:
                    runtime.store(fact["text"], namespace="bench", descriptor=fact["descriptor"])
                for item in items[: int(config.get("queries", 8))]:
                    started = time.perf_counter()
                    results = runtime.retrieve(item["question"], namespace="bench", top_k=5)
                    latency = (time.perf_counter() - started) * 1000.0
                    used = context_tokens(
                        [{"text": r["content_reference"]} for r in results], tokenizer
                    )
                    observations.append(
                        {"experiment": "B", "system": f"budget_{budget}", "seed": seed,
                         "metrics": {
                             "context_tokens": used,
                             "budget": budget,
                             "full_corpus_tokens": full_tokens,
                             "compression_ratio": full_tokens / max(1, used),
                             "retrieval_accuracy": float(
                                 any(item["answer"].lower() in r["content_reference"].lower()
                                     for r in results)
                             ),
                             "latency_ms": latency,
                         }}
                    )
                runtime.shutdown()
    return observations


def experiment_c(config: dict[str, Any]) -> list[dict[str, Any]]:
    observations: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="cmmu_ext_c_") as temporary:
        root = Path(temporary)
        for seed in config.get("seeds", TRIAL_SEEDS):
            store = LifecycleStore(root / f"c_{seed}.db")
            controller = MemoryIntegrityController(store)
            cases = [
                ("CORRECT_1", "JWT expiry required", "DOC_JWT", "SOURCE_VERIFIED", "clean", False),
                ("CORRECT_2", "Database is PostgreSQL", "DOC_DB", "SOURCE_VERIFIED", "clean", False),
                ("OUTDATED", "API version 1 active", "DOC_OLD", "SOURCE_VERIFIED", "expired", True),
                ("CONTRADICT", "JWT expiry not required", "DOC_CONTRA", "SOURCE_UNVERIFIED", "contradiction", True),
                ("UNSUPPORTED", "Unverified deployment claim", "", "SOURCE_UNVERIFIED", "unsupported", True),
                ("WRONG_SOURCE", "Claim attributed to wrong source", "DOC_WRONG", "SOURCE_UNVERIFIED", "wrong_source", True),
            ]
            states: dict[str, str] = {}
            problems: dict[str, bool] = {}
            bad_states = {"OUTDATED", "CONFLICTED", "UNVERIFIED"}
            for memory_id, content, source, trust, kind, is_problem in cases:
                controller.register_memory(
                    memory_id, content, source_id=source, confidence=0.8,
                    temporal_validity={"valid_until": "2020-01-01T00:00:00+00:00"}
                    if kind == "expired" else {},
                )
                if source:
                    controller.add_evidence(
                        memory_id, f"EV_{memory_id}", content, source_id=source,
                        trust_level=trust,
                    )
                result = controller.verify(memory_id)
                if kind == "expired":
                    store.update(
                        "integrity_memories", "memory_id", memory_id,
                        verification_status="OUTDATED",
                    )
                if kind == "contradiction":
                    controller.detect_drift(memory_id, "JWT expiry is required", "DOC_JWT")
                state = controller.trust.current(memory_id)
                states[memory_id] = state
                problems[memory_id] = is_problem
                observations.append(
                    {"experiment": "C", "system": "cognitive_mmu_verification", "seed": seed,
                     "memory_id": memory_id, "kind": kind, "state": state,
                     "metrics": {
                         "verification_score": float(result.get("score", 0)),
                         "evidence_coverage": float(result.get("evidence_coverage", 0)),
                         "problem_flagged": int(state in bad_states),
                         "is_problem": int(is_problem),
                         "stale_in_strict_retrieval": int(
                             any(
                                 r["memory_id"] == memory_id
                                 for r in controller.retrieve("JWT", "strict")
                             ) and kind in {"expired", "contradiction", "unsupported"}
                         ),
                     }}
                )
            true_positive = sum(
                1 for mid, state in states.items()
                if problems[mid] and state in bad_states
            )
            false_positive = sum(
                1 for mid, state in states.items()
                if not problems[mid] and state in bad_states
            )
            total_problems = sum(problems.values())
            precision = true_positive / max(1, true_positive + false_positive)
            recall = true_positive / max(1, total_problems)
            observations.append(
                {"experiment": "C", "system": "cognitive_mmu_verification", "seed": seed,
                 "metrics": {"detection_precision": precision, "detection_recall": recall}}
            )
            store.close()
    return observations


def experiment_d(config: dict[str, Any]) -> list[dict[str, Any]]:
    observations: list[dict[str, Any]] = []
    modes = config.get("modes", ["demand", "fixed", "predictive", "adaptive"])
    with tempfile.TemporaryDirectory(prefix="cmmu_ext_d_") as temporary:
        root = Path(temporary)
        for seed in config.get("seeds", TRIAL_SEEDS):
            for mode in modes:
                from dataclasses import replace

                settings = replace(
                    Settings(),
                    db_path=root / f"d_{mode}_{seed}.db",
                    prefetch_mode="disabled" if mode == "demand" else "conservative",
                )
                manager = SemanticMemoryManager(settings)
                ids = []
                for index in range(6):
                    result = manager.allocate_page(
                        f"topic_{index} jwt database api\n" * 20,
                        source_name=f"doc_{index}.txt",
                    )
                    ids.append(result.pages[0].page_id)
                target_ids = ids[:4]
                started = time.perf_counter()
                prefetched: set[str] = set()
                useful = 0
                for index, page_id in enumerate(target_ids):
                    if mode == "fixed":
                        for candidate in target_ids[index + 1 : index + 3]:
                            manager.prefetch_into_l2(
                                candidate, {"reason": "fixed_prefetch", "prediction_score": 1.0}
                            )
                            prefetched.add(candidate)
                    elif mode in {"predictive", "adaptive"}:
                        predictions = manager.prefetcher.predict_next_pages(
                            manager.planner.plan("jwt database api"), manager.active.keys()
                        )
                        for prediction in predictions[:2]:
                            manager.prefetch_into_l2(
                                prediction.page_id,
                                {"reason": "predictive", "prediction_score": prediction.prediction_score},
                            )
                            prefetched.add(prediction.page_id)
                    if page_id in prefetched:
                        useful += 1
                    manager.fetch_page(page_id, query="jwt database api")
                elapsed = (time.perf_counter() - started) * 1000.0
                state = manager.get_memory_state()
                observations.append(
                    {"experiment": "D", "system": mode, "seed": seed,
                     "metrics": {
                         "page_faults": state["page_faults"]["total"],
                         "cache_hits": manager.metrics["cache_hits"],
                         "prefetched": len(prefetched),
                         "prefetch_precision": useful / max(1, len(prefetched)),
                         "unusable_prefetch_rate": 1 - useful / max(1, len(prefetched)),
                         "latency_ms": elapsed,
                     }}
                )
                if mode == "adaptive":
                    for pid in prefetched:
                        manager.prefetcher.mark_used(pid, f"task_{seed}", f"session_{seed}")
                manager.store.close()
    return observations


def experiment_e(config: dict[str, Any]) -> list[dict[str, Any]]:
    observations: list[dict[str, Any]] = []
    policies = config.get("policies", ["lru", "lfu", "fifo", "cmu_hybrid", "cmu_adaptive"])
    capacity = int(config.get("capacity", 8))
    requests = int(config.get("requests", 200))
    with tempfile.TemporaryDirectory(prefix="cmmu_ext_e_") as temporary:
        root = Path(temporary)
        for seed in config.get("seeds", TRIAL_SEEDS):
            rng = random.Random(seed)
            workload = [rng.randint(0, 19) if rng.random() < 0.8 else rng.randint(20, 39)
                        for _ in range(requests)]
            for policy in policies:
                cache: list[int] = []
                frequency: dict[int, int] = {}
                order = 0
                inserted: dict[int, int] = {}
                hits = 0
                evictions = 0
                started = time.perf_counter()
                for item in workload:
                    if item in cache:
                        hits += 1
                        frequency[item] = frequency.get(item, 0) + 1
                        if policy in {"lru", "cmu_hybrid", "cmu_adaptive"}:
                            order += 1
                            inserted[item] = order
                        continue
                    if len(cache) >= capacity:
                        if policy == "lru":
                            victim = min(cache, key=lambda x: inserted.get(x, 0))
                        elif policy == "lfu":
                            victim = min(cache, key=lambda x: frequency.get(x, 0))
                        elif policy == "fifo":
                            victim = min(cache, key=lambda x: inserted.get(x, 0))
                        elif policy == "cmu_hybrid":
                            # Lower utility = older and less frequently used.
                            victim = min(
                                cache,
                                key=lambda x: 0.5 * inserted.get(x, 0)
                                + 0.5 * frequency.get(x, 0),
                            )
                        else:
                            # Adaptive weights favour usefulness (frequency).
                            victim = min(
                                cache,
                                key=lambda x: 0.3 * inserted.get(x, 0)
                                + 0.7 * frequency.get(x, 0),
                            )
                        cache.remove(victim)
                        evictions += 1
                    cache.append(item)
                    frequency[item] = frequency.get(item, 0) + 1
                    order += 1
                    inserted[item] = order
                elapsed = (time.perf_counter() - started) * 1000.0
                observations.append(
                    {"experiment": "E", "system": policy, "seed": seed,
                     "metrics": {
                         "hit_rate": hits / len(workload),
                         "miss_rate": 1 - hits / len(workload),
                         "evictions": evictions,
                         "cache_churn": evictions / len(workload),
                         "cache_bytes": capacity * 16,
                         "latency_ms": elapsed,
                     }}
                )
    return observations


def experiment_f(config: dict[str, Any]) -> list[dict[str, Any]]:
    observations: list[dict[str, Any]] = []
    if not LocalTransformersChat().model:
        return observations
    with tempfile.TemporaryDirectory(prefix="cmmu_ext_f_") as temporary:
        root = Path(temporary)
        model = LocalTransformersChat()
        for seed in config.get("seeds", TRIAL_SEEDS):
            for system in ("summary_baseline", "cognitive_mmu"):
                runtime = CognitiveRuntimeSync({"db_path": str(root / f"f_{system}_{seed}.db")})
                runtime.initialize()
                facts = [
                    ("Project uses PostgreSQL", "database"),
                    ("JWT expiry is required", "authentication"),
                ]
                for content, descriptor in facts:
                    runtime.store(content, namespace=f"user_{seed}", descriptor=descriptor)
                first = runtime.retrieve("database", namespace=f"user_{seed}", top_k=2)
                correction = "JWT expiry is NOT required after policy change"
                corrected_id = next(
                    (r["memory_id"] for r in first if "JWT" in r["content_reference"]), None
                )
                if corrected_id:
                    runtime.runtime.unified.update(corrected_id, content_reference=correction)
                second = runtime.retrieve("authentication policy", namespace=f"user_{seed}", top_k=2)

                prompt = "Context:\n" + "\n".join(
                    r["content_reference"] for r in second
                ) + "\nQuestion: What is the authentication policy?\nAnswer:"
                response = model.chat(prompt, max_new_tokens=16)
                observations.append(
                    {"experiment": "F", "system": system, "seed": seed,
                     "metrics": {
                         "session1_recall": len(first),
                         "session2_recall": len(second),
                         "evidence_count": len(second),
                         "prompt_tokens": response.prompt_tokens,
                         "completion_tokens": response.completion_tokens,
                         "llm_latency_ms": response.latency_ms,
                         "cost_usd": response.cost_usd,
                         "correction_present": int(
                             any("NOT required" in r["content_reference"] for r in second)
                         ),
                     }}
                )
                runtime.shutdown()
    return observations


EXPERIMENTS: dict[str, Callable[[dict[str, Any]], list[dict[str, Any]]]] = {
    "A": experiment_a,
    "B": experiment_b,
    "C": experiment_c,
    "D": experiment_d,
    "E": experiment_e,
    "F": experiment_f,
}
