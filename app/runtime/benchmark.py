"""Reproducible v1.0 runtime benchmark (basic vs deterministic vs adaptive)."""
from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

from .config import RuntimeConfig
from .sync import CognitiveRuntimeSync

QUERIES = [
    ("backend framework", "FastAPI backend"),
    ("database engine", "SQLite database"),
    ("vector search", "Hybrid retrieval engine"),
]


def _scenario(mode: str, root: Path) -> dict[str, Any]:
    config = RuntimeConfig.from_dict(
        {
            "db_path": str(root / f"{mode}.db"),
            "documents_dir": str(root / "documents"),
            "media_storage_path": str(root / "media"),
            "prefetch_mode": "disabled" if mode == "deterministic" else "conservative",
            "trust_retrieval_policy": "balanced" if mode != "basic" else "exploratory",
        }
    )
    runtime = CognitiveRuntimeSync(config)
    runtime.initialize()
    try:
        for query, expected in QUERIES:
            runtime.store(expected, descriptor=query, namespace="bench", confidence=0.8)
        started = time.perf_counter()
        hits = 0
        for query, expected in QUERIES:
            results = runtime.retrieve(query, namespace="bench")
            hits += int(any(expected.lower() in r["content_reference"].lower() for r in results))
        latency = (time.perf_counter() - started) * 1000.0
        status = runtime.status()
        return {
            "mode": mode,
            "queries": len(QUERIES),
            "retrieval_accuracy": hits / len(QUERIES),
            "latency_ms": round(latency, 3),
            "unified_memories": status["unified_memories"],
            "context_tokens": status["runtime"]["semantic"]["l1"]["used_tokens"],
            "prefetch_mode": config.prefetch_mode,
        }
    finally:
        runtime.shutdown()


def run_release_benchmark() -> dict[str, Any]:
    scenarios = []
    with tempfile.TemporaryDirectory(prefix="cmmu_v10_") as temporary:
        root = Path(temporary)
        for mode in ("basic", "deterministic", "adaptive"):
            scenarios.append(_scenario(mode, root))
    return {
        "metadata": {
            "product": "Cognitive MMU v1.0.0",
            "methodology": "Deterministic synthetic workload; real SQLite and runtime state.",
            "seed": 42,
        },
        "scenarios": scenarios,
        "report_markdown": "\n".join(
            ["# Cognitive MMU v1.0 Runtime Benchmark", ""]
            + [f"- {s['mode']}: accuracy={s['retrieval_accuracy']:.2f}, "
               f"latency_ms={s['latency_ms']}, context_tokens={s['context_tokens']}"
               for s in scenarios]
        ),
    }
