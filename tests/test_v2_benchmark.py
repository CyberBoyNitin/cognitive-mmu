from __future__ import annotations

import json

from app.core.config import Settings
from app.evaluation.benchmark_v2 import (
    benchmark_retrieval_quality,
    run_v2_benchmarks,
)


def test_v2_benchmarks_execute_with_runtime_metrics() -> None:
    result = run_v2_benchmarks(Settings())
    json.dumps(result)
    assert len(result["benchmarks"]) == 5
    names = [b["name"] for b in result["benchmarks"]]
    assert names == [
        "A_predictive_page_retrieval",
        "B_long_horizon_codebase_investigation",
        "C_memory_thrashing",
        "D_retrieval_quality",
        "E_context_and_performance",
    ]
    modes = result["benchmarks"][0]["modes"]
    assert {m["mode"] for m in modes} >= {
        "demand", "conservative", "aggressive"
    }
    for row in modes:
        assert 0.0 <= row["answer_accuracy"] <= 1.0
        assert row["max_l1_tokens"] <= row["l1_budget"]
        assert row["task_latency_ms"] > 0
        assert row["predictions_total"] >= 0
    thrash = result["benchmarks"][2]["configurations"]
    assert all(row["source_pages_intact"] for row in thrash)
    assert any(row["thrashing_events"] > 0 for row in thrash)
    quality = result["benchmarks"][3]["labels"]
    assert {row["k"] for row in quality} == {1, 3, 5}
    assert all(0.0 <= row["precision_at_k"] <= 1.0 for row in quality)
    assert "report_markdown" in result


def test_retrieval_ground_truth_is_reproducible() -> None:
    settings = Settings()
    first = benchmark_retrieval_quality(settings)
    second = benchmark_retrieval_quality(settings)
    assert first["labels"] == second["labels"]
    assert all(row["ground_truth_queries"] == 4 for row in first["labels"])
