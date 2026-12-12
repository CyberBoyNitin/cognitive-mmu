"""Merge all generated benchmark result files into one evidence file.

This module only reads existing JSON results. It never recomputes, estimates or
modifies measurements.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

SUITE_FILES: tuple[tuple[str, str], ...] = (
    ("semantic_and_predictive", "benchmark_results.json"),
    ("kv_cache", "kv_benchmark_results.json"),
    ("governed_memory", "memory_benchmark_results.json"),
    ("multimodal", "multimodal_benchmark_results.json"),
    ("adaptive", "adaptive_benchmark_results.json"),
    ("distributed", "distributed_benchmark_results.json"),
    ("integrity", "integrity_benchmark_results.json"),
    ("runtime_v1", "runtime_benchmark_results.json"),
)


def _label(item: dict[str, Any], kind: str) -> str:
    return str(
        item.get("name")
        or item.get("scenario")
        or item.get("mode")
        or item.get("policy")
        or kind
    )


def gather_all_results(root: Path | str = "data") -> dict[str, Any]:
    root = Path(root)
    suites: list[dict[str, Any]] = []
    all_results: list[dict[str, Any]] = []
    for suite, filename in SUITE_FILES:
        path = root / filename
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        suites.append(
            {
                "suite": suite,
                "source": str(path).replace("\\", "/"),
                "metadata": payload.get("metadata", {}),
                "payload": payload,
            }
        )
        for item in payload.get("benchmarks", []):
            all_results.append(
                {"suite": suite, "kind": "benchmark", "name": _label(item, "benchmark"),
                 "result": item}
            )
        for item in payload.get("scenarios", []):
            all_results.append(
                {"suite": suite, "kind": "scenario", "name": _label(item, "scenario"),
                 "result": item}
            )
        predictive = payload.get("predictive_benchmarks", {})
        for item in predictive.get("benchmarks", []):
            all_results.append(
                {"suite": suite, "kind": "predictive_benchmark",
                 "name": _label(item, "predictive_benchmark"), "result": item}
            )
        for item in payload.get("ablations", []):
            all_results.append(
                {"suite": suite, "kind": "ablation", "name": _label(item, "ablation"),
                 "result": item}
            )
    return {
        "metadata": {
            "product": "Cognitive MMU v1.0.0",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
            "method": "Aggregated verbatim from existing benchmark JSON files; "
                      "no measurement was changed or invented.",
            "sources": [str(root / name).replace("\\", "/") for _, name in SUITE_FILES],
        },
        "summary": {
            "suite_count": len(suites),
            "result_count": len(all_results),
            "kinds": sorted({item["kind"] for item in all_results}),
        },
        "suites": suites,
        "all_results": all_results,
    }
