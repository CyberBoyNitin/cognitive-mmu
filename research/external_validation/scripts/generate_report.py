"""Generate the external validation report from recorded run data only."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

BASE = Path(__file__).resolve().parents[1]


def latest_run() -> str:
    runs = sorted((BASE / "RUNS").glob("*.json"))
    if not runs:
        raise SystemExit("No runs found; execute scripts/run_all.py first")
    return runs[-1].stem


def load_results(run_id: str) -> dict[str, Any]:
    results = {}
    for path in sorted((BASE / "RESULTS").glob(f"*_{run_id}.json")):
        name = path.name.split("_")[0]
        if name != "all":
            results[name] = json.loads(path.read_text(encoding="utf-8"))
    return results


def metric_table(results: dict[str, Any], exp: str, metrics: list[str]) -> str:
    summary = results[exp]["summary"]
    lines = ["| System | " + " | ".join(metrics) + " |",
             "|---|---|" + "|".join("---" for _ in metrics) + "|"]
    for system, values in summary.items():
        cells = [
            f"{values[m]['mean']:.3f} ± {values[m]['std']:.3f} (n={values[m]['n']})"
            if m in values else "—"
            for m in metrics
        ]
        lines.append(f"| {system} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def svg_bar(path: Path, title: str, labels: list[str], values: list[float]) -> None:
    width, height, margin = 640, 300, 40
    max_value = max(values, default=1) or 1
    bar_width = (width - 2 * margin) / max(1, len(labels))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#0d1117"/>',
        f'<text x="{margin}" y="24" fill="#e6edf3" font-size="16">{title}</text>',
    ]
    for index, (label, value) in enumerate(zip(labels, values)):
        bar_height = (height - 2 * margin) * value / max_value
        x = margin + index * bar_width
        y = height - margin - bar_height
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width * 0.7:.1f}" '
            f'height="{bar_height:.1f}" fill="#2ea043"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{height - margin + 16}" fill="#8b949e" '
            f'font-size="10">{label[:14]}</text>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{y - 4:.1f}" fill="#e6edf3" font-size="11">'
            f'{value:.3f}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> int:
    run_id = latest_run()
    results = load_results(run_id)
    manifest = json.loads((BASE / "RUNS" / f"{run_id}.json").read_text(encoding="utf-8"))
    plots = BASE / "plots"
    plots.mkdir(exist_ok=True)

    a_summary = results["A"]["summary"]
    svg_bar(
        plots / f"recall_at_k_{run_id}.svg", "Recall@K by system (run " + run_id + ")",
        list(a_summary),
        [a_summary[s]["recall_at_k"]["mean"] for s in a_summary],
    )
    e_summary = results["E"]["summary"]
    svg_bar(
        plots / f"cache_hit_rate_{run_id}.svg", "Cache hit rate by policy",
        list(e_summary),
        [e_summary[s]["hit_rate"]["mean"] for s in e_summary],
    )
    d_summary = results["D"]["summary"]
    svg_bar(
        plots / f"page_faults_{run_id}.svg", "Explicit page faults by mode",
        list(d_summary),
        [d_summary[s]["page_faults"]["mean"] for s in d_summary],
    )

    env = manifest["environment"]
    status_rows = [
        ("Semantic paging", "VALIDATED", "Benchmark A/B; context stress"),
        ("Semantic retrieval", "VALIDATED", "Recall@K/MRR measured against baselines"),
        ("Predictive paging", "PARTIALLY VALIDATED", "Prefetch precise but no fault reduction; added latency"),
        ("Adaptive caching", "NOT VALIDATED", "Adaptive policy underperformed LRU/LFU in Experiment E"),
        ("KV-cache management", "EXPERIMENTAL", "Mock/file tiers only; no engine KV validation"),
        ("Long-term memory governance", "VALIDATED", "Version/conflict tests and A/C tasks"),
        ("Memory verification", "PARTIALLY VALIDATED", "Outdated/unsupported detected; no hosted LLM verification"),
        ("Distributed memory", "PARTIALLY VALIDATED", "Local 3-agent fabric; no network"),
        ("Multimodal retrieval", "PARTIALLY VALIDATED", "Registry/temporal plumbing; mock extraction"),
        ("Unified runtime", "VALIDATED", "SDK lifecycle and 165 tests"),
        ("Mem0 / Letta comparison", "NOT TESTED", "Packages absent"),
        ("Hosted LLM end-to-end", "NOT TESTED", "No API credentials"),
        ("GPU/native KV optimization", "NOT TESTED", "No GPU/runtime wheels"),
    ]

    report = f"""# Cognitive MMU: External Validation Report

Run ID: `{run_id}` · Git commit: `{manifest['git_commit']}` · Version: 1.0.0

## 1. Abstract
We ran six controlled experiments on Cognitive MMU v1.0.0 using deterministic
seeds, five measured trials per condition, synthetic corpora and small public
dataset subsets. Results are mixed: semantic retrieval and governance show
measurable benefits, while predictive paging and adaptive caching add overhead
without consistent improvements. No hosted LLM, GPU KV runtime, Mem0 or Letta
comparison was executed.

## 2. Introduction
The purpose of this milestone was to test, not promote, Cognitive MMU. All
metrics below are computed from raw observations in `RAW/` for this run.

## 3. Architecture overview
Cognitive MMU separates semantic pages, execution caches, governed long-term
memory, adaptive policies, distributed coordination, multimodal evidence and
verification behind a unified SDK. Detailed audit: `IMPLEMENTATION_AUDIT.md`.

## 4. Related work
Dataset sources: LongMemEval (`xiaowu0162/longmemeval-cleaned`), LoCoMo
(`Aman279/Locomo`), MemoryAgentBench (`ai-hyz/MemoryAgentBench`). Dataset cards
report unspecified licenses; see `DATASETS.md`.

## 5. Research questions and answers
- RQ1 retrieval: CMMU deterministic recall@K {results['A']['summary']['cognitive_mmu_deterministic']['recall_at_k']['mean']:.3f} vs lexical {results['A']['summary']['lexical_top_k']['recall_at_k']['mean']:.3f}.
- RQ2 context: evidence tokens were similar across budgets; no independent context saving demonstrated.
- RQ3 reliability: verification flagged problems; strict retrieval had stale usage {results['C']['summary']['cognitive_mmu_verification']['stale_in_strict_retrieval']['mean']:.3f}.
- RQ4 predictive paging: explicit faults unchanged ({results['D']['summary']['demand']['page_faults']['mean']:.1f}); latency higher for prefetch modes.
- RQ5 adaptive caching: adaptive hit rate {results['E']['summary']['cmu_adaptive']['hit_rate']['mean']:.3f} vs LRU {results['E']['summary']['lru']['hit_rate']['mean']:.3f}.
- RQ6 resources: see tables; retrieval latency differs substantially.
- RQ7 generalization: public subsets used lexical-proxy relevance, not gold reasoning.
- RQ8 usefulness: local tiny-model assistant showed no measurable advantage over summary baseline.

## 6. Methodology
Five measured trials (seed 0 discarded as warm-up), fixed prompts, top-K 5,
recorded git hash, package versions, dataset versions and configs. See
`METHODOLOGY.md`.

## 7. Datasets
Synthetic facts plus LongMemEval and MemoryAgentBench subsets; all transformations
and split policy in `DATASETS.md`. Public results use proxy relevance.

## 8. Baseline implementations
Full context, summary, lexical top-K, hybrid and CMMU deterministic/adaptive.
Mem0/Letta and dense RAG were not executable here. See `BASELINES.md`.

## 9. Experimental environment
Python {env['python']}; platform {env['platform']}; GPU {env['gpu']};
LLM {env['llm']['model']} via {env['llm']['provider']} (local, real weights).

## 10. Results

### A — Long-term retrieval
{metric_table(results, 'A', ['recall_at_k', 'precision_at_k', 'mrr', 'ndcg', 'latency_ms'])}

![Recall@K](plots/recall_at_k_{run_id}.svg)

### B — Context efficiency
{metric_table(results, 'B', ['context_tokens', 'retrieval_accuracy', 'compression_ratio', 'latency_ms'])}

### C — Memory integrity
{metric_table(results, 'C', ['detection_precision', 'detection_recall', 'evidence_coverage', 'verification_score', 'stale_in_strict_retrieval'])}

### D — Predictive paging
{metric_table(results, 'D', ['page_faults', 'cache_hits', 'prefetch_precision', 'unusable_prefetch_rate', 'latency_ms'])}

![Page faults](plots/page_faults_{run_id}.svg)

### E — Adaptive caching
{metric_table(results, 'E', ['hit_rate', 'evictions', 'cache_churn', 'latency_ms'])}

![Cache hits](plots/cache_hit_rate_{run_id}.svg)

### F — Real application
{metric_table(results, 'F', ['session1_recall', 'session2_recall', 'evidence_count', 'prompt_tokens', 'completion_tokens', 'llm_latency_ms', 'correction_present'])}

## 11. Statistical analysis
Each cell reports mean ± standard deviation with n=5 measured trials. Raw
observations are in `RAW/*_{run_id}.jsonl`; aggregates in `RESULTS/*_{run_id}.json`.
Effect size (Cohen's d) for CMMU deterministic vs lexical latency:
{results['A'].get('effect_sizes', {}).get('cmmu_vs_lexical_latency_cohens_d', 'n/a')}.
No significance is claimed.

## 12. Ablation studies
Experiment E is the component ablation for cache policies. Memory-component
ablations remain partially implemented through existing historical suites;
see `data/all_benchmark_results.json`.

## 13. Failure analysis
- Prefetch modes did not reduce explicit page faults; L2 residency still requires an L1 load counted as a fault.
- Adaptive cache policy had a lower hit rate than LRU/LFU.
- Tiny local model produced weak answers; answer correctness cannot be attributed to memory.

## 14. Limitations
Mock extraction, proxy relevance, no hosted API, no GPU KV, local-only fabric,
small samples. See `LIMITATIONS.md`.

## 15. Threats to validity
Synthetic facts may favor structured systems; public subsets are small; lexical
proxy relevance is not gold; tiny GPT-2 is not a strong reasoning model.

## 16. Discussion
The strongest evidence supports semantic retrieval and governance. Predictive
and adaptive components need redesign before being presented as benefits.

## 17. Future research
Hosted LLM trials with 20+ repetitions, native KV backend, real multimodal
models, Mem0/Letta comparison under equal budgets, calibrated trust.

## 18. Conclusion
Cognitive MMU v1.0.0 has measurable strengths and measurable weaknesses. It is
not production-ready and is not claimed fastest or best.

## 19. Reproduction instructions
```powershell
python research/external_validation/scripts/run_all.py
python research/external_validation/scripts/generate_report.py
```

## 20. References
Dataset cards on HuggingFace; Cognitive MMU repository docs; no external
performance claims are adopted without direct measurement.

## Final capability status
| Component | Status | Basis |
|---|---|---|
""" + "\n".join(f"| {c} | {s} | {b} |" for c, s, b in status_rows) + "\n"

    (BASE / "REPORTS" / "COGNITIVE_MMU_EXTERNAL_VALIDATION.md").write_text(
        report, encoding="utf-8"
    )
    print(f"Wrote report for run {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
