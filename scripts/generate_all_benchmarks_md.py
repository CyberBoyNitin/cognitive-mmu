"""Build ONE markdown file with every benchmark and its measured values.

Reads only existing JSON results; no numbers are invented.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESEARCH = ROOT / "research" / "external_validation"
OUTPUT = ROOT / "ALL_BENCHMARKS.md"

COMMANDS = [
    ("Semantic + predictive paging", "python -m app.main benchmark"),
    ("KV cache", "python -m app.main kv benchmark"),
    ("Governed memory", "python -m app.main memory benchmark"),
    ("Multimodal", "python -m app.main multimodal benchmark"),
    ("Adaptive", "python -m app.main cognitive benchmark-run"),
    ("Distributed", "python -m app.main distributed benchmark"),
    ("Integrity", "python -m app.main integrity benchmark"),
    ("v1.0 runtime", "python -m app.main runtime benchmark"),
    ("External validation", "python research/external_validation/scripts/run_all.py"),
]


def flatten_numbers(value: Any, prefix: str = "", depth: int = 0) -> dict[str, float]:
    found: dict[str, float] = {}
    if depth > 3:
        return found
    if isinstance(value, bool):
        return found
    if isinstance(value, (int, float)):
        found[prefix or "value"] = float(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, (dict, int, float)) and not isinstance(item, bool):
                found.update(flatten_numbers(item, f"{prefix}.{key}" if prefix else key, depth + 1))
    return found


def fmt(value: float) -> str:
    if abs(value) >= 1000:
        return f"{value:,.1f}"
    return f"{value:.4f}".rstrip("0").rstrip(".")


def compact_metrics(result: dict[str, Any], limit: int = 6) -> str:
    numbers = flatten_numbers(result)
    for key in ("results", "modes"):
        rows = result.get(key)
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, dict):
                    continue
                label = str(
                    row.get("policy") or row.get("mode") or row.get("name") or key
                )
                for metric_name, value in flatten_numbers(row).items():
                    if any(
                        token in metric_name for token in (
                            "accuracy", "recall", "precision", "latency",
                            "evictions", "hit", "rate", "ms"
                        )
                    ):
                        numbers[f"{label}.{metric_name}"] = value
    preferred = [key for key in numbers if any(
        token in key.lower() for token in (
            "accuracy", "recall", "precision", "mrr", "ndcg", "latency",
            "fault", "hit", "token", "utility", "success", "rate", "count", "bytes"
        )
    )]
    keys = (preferred or list(numbers))[:limit]
    return "; ".join(f"{key.split('.')[-1]}={fmt(numbers[key])}" for key in keys) or "—"


def scenario_label(entry: dict[str, Any]) -> str:
    result = entry.get("result", {})
    if entry.get("kind") == "ablation" and isinstance(result, dict):
        disabled = result.get("disabled")
        if isinstance(disabled, list) and disabled:
            return "ablation:" + ",".join(str(item) for item in disabled)
    return str(entry.get("name", "scenario"))


def latest_external_run() -> str | None:
    runs = sorted((RESEARCH / "RUNS").glob("*.json"))
    return runs[-1].stem if runs else None


def main() -> int:
    aggregate = json.loads((DATA / "all_benchmark_results.json").read_text(encoding="utf-8"))
    suites: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in aggregate["all_results"]:
        suites[entry["suite"]].append(entry)

    lines = [
        "# Cognitive MMU — All Benchmarks and Measured Results",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} · Source: "
        "`data/all_benchmark_results.json` and `research/external_validation/`.",
        "",
        "This is a consolidated index. Values come from recorded JSON results. "
        "Mock/simulated components are labelled in the source suites; no new "
        "measurement is performed here.",
        "",
        "## 1. How to run every suite",
        "",
        "| Suite | Command |",
        "|---|---|",
    ]
    lines.extend(f"| {name} | `{cmd}` |" for name, cmd in COMMANDS)
    lines.extend(
        [
            "",
            "One-command aggregation of all eight historical suites:",
            "`python scripts/gather_benchmarks.py --out data/all_benchmark_results.json`",
            "",
            "## 2. Suite inventory",
            "",
            "| Suite | Scenarios / ablations | Kinds |",
            "|---|---:|---|",
        ]
    )
    for suite, entries in sorted(suites.items()):
        kinds = sorted({entry["kind"] for entry in entries})
        lines.append(f"| {suite} | {len(entries)} | {', '.join(kinds)} |")

    lines.extend(["", "## 3. All historical scenarios and measured values", ""])
    for suite, entries in sorted(suites.items()):
        lines.extend([f"### {suite}", "", "| Scenario | Type | Key measured values |", "|---|---|---|"])
        for entry in entries:
            name = scenario_label(entry).replace("|", "/")
            lines.append(
                f"| {name} | {entry['kind']} | {compact_metrics(entry['result'])} |"
            )
        lines.append("")

    run_id = latest_external_run()
    lines.extend(["## 4. External validation experiments", ""])
    if run_id:
        lines.append(f"Latest run: `{run_id}` (raw observations in `research/external_validation/RAW/`).")
        lines.extend(["", "| Experiment | Key measured means (n=5) |", "|---|---|"])
        for name in "ABCDEF":
            path = RESEARCH / "RESULTS" / f"{name}_{run_id}.json"
            if not path.is_file():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            parts = []
            for system, metrics in data["summary"].items():
                interesting = [
                    f"{key}={fmt(metrics[key]['mean'])}"
                    for key in metrics
                    if any(
                        token in key for token in (
                            "recall", "precision", "mrr", "ndcg", "latency",
                            "fault", "hit", "accuracy", "tokens", "coverage", "detection",
                        )
                    )
                ][:4]
                parts.append(f"{system}: " + ", ".join(interesting))
            lines.append(f"| {name} | " + "; ".join(parts) + " |")
    else:
        lines.append("No external validation run recorded.")

    lines.extend(
        [
            "",
            "## 5. Design-only benchmarks",
            "",
            "`benchmarks/design/` contains the scientific protocol for future "
            "experiments (research questions, baselines, datasets, metrics, "
            "fairness, execution plan). Those experiments are not yet executed.",
            "",
            "## 6. Interpretation limits",
            "",
            "- GPU, vLLM, LMCache and SGLang paths were not available; KV cache results are simulated.",
            "- Multimodal extraction adapters are deterministic mocks; originals are preserved.",
            "- Public dataset subsets use lexical-proxy relevance where gold answers require reasoning.",
            "- The local tiny GPT-2 is a real model but weak; answer correctness is not claimed.",
            "- No Mem0, Letta, hosted LLM or dense-vector RAG comparison was executed.",
            "",
        ]
    )
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUTPUT} with {len(aggregate['all_results'])} historical scenarios")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
