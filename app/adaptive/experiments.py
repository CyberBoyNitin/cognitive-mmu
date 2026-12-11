"""Reproducible policy comparison and ablation experiments."""
from __future__ import annotations

import random
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore
from .cache_policy import CacheCandidate, CachePolicyEngine
from .controller import AdaptiveMemoryController
from .feedback import FeedbackLoop


def _workload(seed: int, size: int = 40) -> list[list[CacheCandidate]]:
    rng = random.Random(seed)
    rounds = []
    for _ in range(8):
        candidates = []
        for index in range(size):
            candidates.append(
                CacheCandidate(
                    cache_id=f"CACHE_{index:03d}",
                    last_access=rng.uniform(0, 1000),
                    access_count=rng.randint(1, 20),
                    byte_size=rng.randint(1024, 1_000_000),
                    restore_cost_ms=rng.uniform(0.1, 50),
                    task_relevance=rng.random(),
                    pinned=rng.random() < 0.05,
                    in_flight=rng.random() < 0.05,
                )
            )
        rounds.append(candidates)
    return rounds


class ExperimentEngine:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()

    def compare_policies(
        self, policies: list[str], seed: int = 7, trials: int = 3
    ) -> dict[str, Any]:
        results = []
        for policy in policies:
            engine = CachePolicyEngine(
                self.store, replace(self.settings, adaptive_policy="hybrid")
            )
            evals = [
                engine.evaluate(_workload(seed + trial), policy)
                for trial in range(trials)
            ]
            results.append(
                {
                    "policy": policy,
                    "trials": trials,
                    "mean_evictions": sum(e["evictions"] for e in evals) / trials,
                    "protected_violations": sum(e["protected_violations"] for e in evals),
                    "raw": evals,
                }
            )
        experiment_id = f"EXP_{self.store.next_sequence('experiment'):06d}"
        payload = {
            "experiment_id": experiment_id, "name": "cache_policy_comparison",
            "seed": seed, "policy": ",".join(policies), "trials": trials,
            "results_json": results, "created_at": utc_now(),
        }
        self.store.insert("experiments", **payload)
        return {
            "experiment_id": experiment_id, "name": "cache_policy_comparison",
            "seed": seed, "trials": trials, "results": results,
        }

    def ablation(
        self, controller: AdaptiveMemoryController, disabled: list[str]
    ) -> dict[str, Any]:
        before = controller.status()["feedback"]
        settings_patch = {}
        if "adaptive_retrieval" in disabled:
            settings_patch["retrieval_adaptation_enabled"] = False
        if "predictive_optimization" in disabled:
            settings_patch["predictive_adaptation_enabled"] = False
        if "cache_management" in disabled:
            settings_patch["cache_adaptation_enabled"] = False
        if "scheduler" in disabled:
            settings_patch["scheduler_enabled"] = False
        if "feedback_learning" in disabled:
            settings_patch["feedback_learning_rate"] = 0.0
        ablated = replace(self.settings, **settings_patch)
        store = LifecycleStore(ablated.db_path)
        try:
            alt = AdaptiveMemoryController(store, ablated)
            alt.bind("ABLATION", "ABLATION_TASK")
            cycle = alt.feedback_cycle(
                success=True, latency_ms=12.0, retrieval_strategy="hybrid",
                prediction_policy="rule", retrieval_success=True,
                retrieval_latency_ms=2.0, prefetch_useful=False,
            )
            after = alt.status()["feedback"]
        finally:
            store.close()
        return {
            "disabled": disabled,
            "before_cycles": before["cycles"],
            "ablated_cycles": after["cycles"],
            "ablated_decision": cycle["decision_id"],
            "note": "Ablation changes only configuration; governance/security are untouched.",
        }

    def list_experiments(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.store.rows("experiments", order="created_at DESC", limit=limit)
