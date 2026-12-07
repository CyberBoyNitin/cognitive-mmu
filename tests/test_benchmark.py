from __future__ import annotations

import json

from app.core.config import Settings
from app.evaluation.benchmark import run_all_benchmarks


def test_benchmark_produces_real_measurements() -> None:
    result = run_all_benchmarks(Settings())
    json.dumps(result)  # machine-readable output must be serializable
    assert len(result["benchmarks"]) == 3
    multihop = result["benchmarks"][0]["measurements"]
    assert 0.0 <= multihop["answer_accuracy"] <= 1.0
    assert multihop["answer_accuracy"] > 0.0
    assert multihop["page_faults"] > 0
    assert multihop["max_l1_tokens"] <= multihop["l1_budget"]
    assert multihop["total_source_corpus_tokens"] > 0
    assert multihop["end_to_end_latency_ms"] > 0
    stress = result["benchmarks"][1]["measurements"]
    assert stress["corpus_exceeds_budget"]
    assert stress["l1_never_exceeds_budget"]
    assert stress["source_content_unchanged"]
    retention = result["benchmarks"][2]["measurements"]
    assert retention["all_pinned_pages_retained"]
