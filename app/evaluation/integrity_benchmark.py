"""v0.9 memory-integrity benchmarks with reproducible synthetic datasets."""
from __future__ import annotations

import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..core.config import Settings
from ..integrity.controller import MemoryIntegrityController
from ..memory_lifecycle.store import LifecycleStore

DATASET = [
    ("MEM_CORRECT_1", "JWT expiry configured", "DOC_JWT", "jwt config", True, False),
    ("MEM_CORRECT_2", "PostgreSQL used by project", "DOC_DB", "database config", True, False),
    ("MEM_CORRECT_3", "API version 2 active", "DOC_API", "api version", True, False),
    ("MEM_OUTDATED", "API version 1 active", "DOC_OLD", "api version", False, True),
    ("MEM_CONTRADICT", "JWT expiry not required", "DOC_CONTRA", "jwt config", False, False),
    ("MEM_UNSUPPORTED", "Unverified deployment claim", "", "deployment", False, False),
]


def _seed(controller: MemoryIntegrityController) -> None:
    for memory_id, content, source_id, _descriptor, has_evidence, outdated in DATASET:
        controller.register_memory(
            memory_id, content, source_id=source_id,
            provenance={"dataset": "v09_synthetic"},
            temporal_validity={
                "category": "external_info" if outdated else "project_config",
                **({"valid_until": "2020-01-01T00:00:00+00:00"} if outdated else {}),
            },
        )
        if has_evidence:
            controller.add_evidence(
                memory_id, f"EVD_{memory_id}", content,
                source_id=source_id, trust_level="SOURCE_VERIFIED",
            )


def _run_mode(settings: Settings, root: Path, mode: str) -> dict[str, Any]:
    s = replace(settings, db_path=root / "integrity.db")
    store = LifecycleStore(s.db_path)
    controller = MemoryIntegrityController(store, s)
    try:
        _seed(controller)
        started = time.perf_counter()
        if mode == "standard_semantic":
            results = [{"memory_id": item[0]} for item in DATASET]
            policy = "exploratory"
        elif mode == "governed_provenance":
            results = controller.retrieve("jwt config api version", "exploratory")
            policy = "exploratory"
        else:
            for mid, *_ in DATASET:
                controller.verify(mid)
                row = store.get("integrity_memories", "memory_id", mid)
                if row and controller.temporal.is_expired(row):
                    controller.trust.transition(mid, "OUTDATED", "temporal validity expired")
            controller.detect_drift("MEM_CONTRADICT", "JWT expiry is required", "DOC_JWT")
            results = controller.retrieve("jwt config api version", "strict")
            policy = "strict"
        latency = (time.perf_counter() - started) * 1000.0
        returned = {r["memory_id"] for r in results}
        correct = {m[0] for m in DATASET if m[4]}
        unsupported = {"MEM_UNSUPPORTED"}
        return {
            "mode": mode,
            "retrieval_precision": len(returned & correct) / len(returned) if returned else 0.0,
            "false_acceptance_rate": len(returned & unsupported) / len(unsupported),
            "false_rejection_rate": len(correct - returned) / len(correct),
            "outdated_detected": controller.trust.current("MEM_OUTDATED") == "OUTDATED",
            "contradiction_detected": controller.trust.current("MEM_CONTRADICT") == "CONFLICTED",
            "latency_ms": round(latency, 3),
            "status": controller.status(),
            "policy": policy,
        }
    finally:
        store.close()


def run_all_integrity_benchmarks(settings: Settings | None = None) -> dict[str, Any]:
    base = settings or Settings()
    scenarios = []
    with tempfile.TemporaryDirectory(prefix="cmmu_v9_") as temporary:
        root = Path(temporary)
        for index, mode in enumerate(
            ("standard_semantic", "governed_provenance", "trust_aware")
        ):
            scenarios.append(_run_mode(base, root / f"mode_{index}", mode))
    ablations = []
    with tempfile.TemporaryDirectory(prefix="cmmu_v9_abl_") as temporary:
        root = Path(temporary)
        for index, disabled in enumerate(
            (["verification"], ["temporal"], ["drift"], ["quarantine"])
        ):
            s = replace(base, db_path=root / f"abl_{index}.db")
            store = LifecycleStore(s.db_path)
            controller = MemoryIntegrityController(store, s)
            try:
                _seed(controller)
                if "verification" not in disabled:
                    controller.verify("MEM_CORRECT_1")
                if "temporal" not in disabled:
                    controller.temporal.is_expired(
                        store.get("integrity_memories", "memory_id", "MEM_OUTDATED")
                    )
                if "drift" not in disabled:
                    controller.detect_drift("MEM_CONTRADICT", "JWT expiry configured")
                ablations.append(
                    {
                        "disabled": disabled,
                        "status": controller.status()["by_trust_state"],
                        "events": controller.telemetry.stats()["total"],
                    }
                )
            finally:
                store.close()
    return {
        "metadata": {
            "product": "Cognitive MMU v0.9",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
            "methodology": "Deterministic synthetic memories; real verification runs, trust transitions and telemetry.",
        },
        "scenarios": scenarios,
        "ablations": ablations,
        "report_markdown": "\n".join(
            ["# Cognitive MMU v0.9 Integrity Benchmarks", ""]
            + [f"- {s['mode']}: precision={s['retrieval_precision']:.2f}, "
               f"false_accept={s['false_acceptance_rate']:.2f}, "
               f"outdated_detected={s['outdated_detected']}, "
               f"latency_ms={s['latency_ms']}" for s in scenarios]
            + [f"- ablation {a['disabled']}: states={a['status']}" for a in ablations]
        ),
    }
