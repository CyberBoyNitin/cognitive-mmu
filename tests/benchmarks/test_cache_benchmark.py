from __future__ import annotations

import json

from app.core.config import Settings
from app.evaluation.cache_benchmark import run_all_cache_benchmarks


def test_cache_benchmarks_are_real_and_serializable() -> None:
    result = run_all_cache_benchmarks(Settings())
    json.dumps(result)
    scenarios = {s["scenario"]: s for s in result["scenarios"]}
    assert set(scenarios) == {
        "exact_prefix", "baseline_comparison", "hierarchy",
        "semantic_materialization", "long_horizon", "integrity", "memory_pressure",
    }
    assert scenarios["baseline_comparison"]["recompute_only"]["prefill_tokens_total"] > 0
    assert scenarios["long_horizon"]["turns"]
    assert scenarios["exact_prefix"]["cache_hits"] >= 1
    assert scenarios["exact_prefix"]["prefill_tokens_avoided"] > 0
    hierarchy = scenarios["hierarchy"]
    assert hierarchy["gpu_to_cpu"]["status"] == "completed"
    assert hierarchy["cpu_to_gpu"]["status"] == "completed"
    assert hierarchy["cpu_to_nvme"]["status"] == "completed"
    assert hierarchy["nvme_to_cpu"]["status"] == "completed"
    assert all(t["byte_count"] > 0 for t in hierarchy["transfers"] if t["status"] == "completed")
    semantic = scenarios["semantic_materialization"]
    assert semantic["identical_context_hit"] is True
    assert semantic["different_session_hit"] is False
    assert semantic["changed_prefix_hit"] is False
    integrity = scenarios["integrity"]
    assert integrity["partial_write_rejected"] is True
    assert integrity["safe_recompute_status"] == "prefill_computed"
    assert integrity["position_verdict"]["result"] != "EXACT_MATCH"
    assert "report_markdown" in result
