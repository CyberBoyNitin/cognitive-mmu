"""Markdown report generation for v0.3 cache benchmarks."""
from __future__ import annotations

from typing import Any


def build_cache_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Cognitive MMU v0.3 — KV Cache Benchmark Report",
        "",
        f"Generated: {report['metadata']['generated_at']}",
        f"Runtime: {report['metadata']['runtime']}",
        "",
        report["metadata"]["methodology"],
        "",
    ]
    for scenario in report["scenarios"]:
        name = scenario.get("scenario", "unknown")
        lines.extend([f"## {name}", ""])
        if name == "exact_prefix":
            lines.append(
                f"- Trials: {len(scenario.get('trials', []))}; "
                f"hits: {scenario.get('cache_hits', 0)}"
            )
            lines.append(
                f"- Prefill tokens recomputed: {scenario.get('prefill_tokens_total', 0)}; "
                f"avoided: {scenario.get('prefill_tokens_avoided', 0)}"
            )
        elif name == "baseline_comparison":
            cmu = scenario["cmu_managed"]
            recompute = scenario["recompute_only"]
            lines.append(
                f"- CMMU managed: hits {cmu.get('cache_hits', 0)}, "
                f"prefill avoided {cmu.get('prefill_tokens_avoided', 0)}, "
                f"latency {cmu.get('prefill_latency_ms_total', 0)} ms"
            )
            lines.append(
                f"- Recompute only: tokens {recompute['prefill_tokens_total']}, "
                f"latency {recompute['latency_ms_total']} ms"
            )
        elif name == "long_horizon":
            lines.append(
                f"- Turns: {len(scenario.get('turns', []))}; hits: {scenario.get('cache_hits', 0)}"
            )
            lines.append(
                f"- Prefill tokens: {scenario.get('prefill_tokens_total', 0)}; "
                f"avoided: {scenario.get('prefill_tokens_avoided', 0)}"
            )
            lines.append(f"- Predictive KV prefetch: {scenario.get('predictive_kv_prefetch')}")
        elif name == "hierarchy":
            for key in ("gpu_to_cpu", "cpu_to_gpu", "cpu_to_nvme", "nvme_to_cpu"):
                value = scenario.get(key)
                if value:
                    lines.append(
                        f"- {key}: {value.get('status')}, {value.get('byte_count', 0)} bytes, "
                        f"{round(value.get('duration_ms', 0), 3)} ms"
                    )
        elif name == "semantic_materialization":
            for key in ("identical_context_hit", "different_session_hit", "changed_prefix_hit"):
                lines.append(f"- {key}: {scenario.get(key)}")
        elif name == "integrity":
            lines.append(f"- Partial write rejected: {scenario.get('partial_write_rejected')}")
            lines.append(f"- Restore status: {scenario.get('restore_status')}")
            lines.append(f"- Safe recompute: {scenario.get('safe_recompute_status')}")
            lines.append(f"- Position verdict: {scenario.get('position_verdict')}")
        elif name == "memory_pressure":
            lines.append(f"- Admission rejections: {scenario.get('admission_rejections')}")
            lines.append(f"- CPU used/capacity: {scenario.get('cpu_used_bytes')}/{scenario.get('cpu_capacity_bytes')}")
            lines.append(f"- Eviction candidate: {scenario.get('eviction_candidate')}")
        lines.append("")
    return "\n".join(lines)
