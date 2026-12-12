from __future__ import annotations

import json
from pathlib import Path

from app.evaluation.aggregate_benchmarks import gather_all_results


def test_all_benchmark_results_are_gathered() -> None:
    root = Path(__file__).resolve().parents[1] / "data"
    result = gather_all_results(root)
    json.dumps(result)
    assert result["summary"]["suite_count"] == 8
    assert result["summary"]["result_count"] >= 40
    assert len(result["suites"]) == 8
    assert {item["suite"] for item in result["all_results"]} >= {
        "semantic_and_predictive", "kv_cache", "governed_memory", "multimodal",
        "adaptive", "distributed", "integrity", "runtime_v1",
    }
