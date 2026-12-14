"""One-command external validation runner. Never overwrites previous runs."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]
sys.path.insert(0, str(ROOT))

from research.external_validation.adapters.experiments import EXPERIMENTS  # noqa: E402
from research.external_validation.adapters.stats import aggregate, cohens_d  # noqa: E402
from research.external_validation.adapters import llm_adapters  # noqa: E402

STAT_KEYS: dict[str, list[str]] = {
    "A": ["precision_at_k", "recall_at_k", "mrr", "ndcg", "exact_match", "context_tokens", "latency_ms"],
    "B": ["context_tokens", "compression_ratio", "retrieval_accuracy", "latency_ms"],
    "C": ["detection_precision", "detection_recall", "verification_score",
          "evidence_coverage", "stale_in_strict_retrieval", "problem_flagged"],
    "D": ["page_faults", "cache_hits", "prefetch_precision", "unusable_prefetch_rate", "latency_ms"],
    "E": ["hit_rate", "miss_rate", "evictions", "cache_churn", "cache_bytes", "latency_ms"],
    "F": ["session1_recall", "session2_recall", "evidence_count", "prompt_tokens",
          "completion_tokens", "llm_latency_ms", "cost_usd", "correction_present"],
}


def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unavailable"


def _versions() -> dict[str, str]:
    result = {}
    for name in ("torch", "transformers", "datasets", "fastapi", "pytest"):
        try:
            module = __import__(name)
            result[name] = getattr(module, "__version__", "unknown")
        except Exception:
            result[name] = "not installed"
    return result


def main() -> int:
    run_id = time.strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:6]
    for folder in ("RAW", "RESULTS", "RUNS", "REPORTS", "plots"):
        (BASE / folder).mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "git_commit": _git_hash(),
        "cognitive_mmu_version": "1.0.0",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
        "environment": {
            "python": sys.version.split()[0], "platform": platform.platform(),
            "processor": platform.processor(), "packages": _versions(),
            "gpu": "unavailable", "llm": llm_adapters.capabilities(),
        },
        "experiments": {},
    }
    combined: list[dict[str, Any]] = []
    for name in ("A", "B", "C", "D", "E", "F"):
        config_path = BASE / "CONFIGS" / f"{name}.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        entry: dict[str, Any] = {"config": config, "status": "RUNNING"}
        try:
            started = time.perf_counter()
            observations = EXPERIMENTS[name](config)
            warmup = config.get("warmup_seed", 0)
            measured = [o for o in observations if o.get("seed") != warmup]
            entry["warmup_discarded"] = len(observations) - len(measured)
            entry["trial_count"] = len(measured)
            entry["elapsed_seconds"] = round(time.perf_counter() - started, 3)
            entry["status"] = "COMPLETED"
            raw_path = BASE / "RAW" / f"{name}_{run_id}.jsonl"
            raw_path.write_text("", encoding="utf-8")
            with raw_path.open("a", encoding="utf-8") as handle:
                for observation in observations:
                    handle.write(json.dumps(observation, ensure_ascii=False) + "\n")
            aggregate_result = {
                "experiment": name,
                "run_id": run_id,
                "observations": measured,
                "summary": aggregate(measured, STAT_KEYS[name]),
            }
            if name == "A":
                deterministic = [
                    float(o["metrics"].get("latency_ms", 0))
                    for o in measured if o.get("system") == "cognitive_mmu_deterministic"
                ]
                lexical = [
                    float(o["metrics"].get("latency_ms", 0))
                    for o in measured if o.get("system") == "lexical_top_k"
                ]
                aggregate_result["effect_sizes"] = {
                    "cmmu_vs_lexical_latency_cohens_d": cohens_d(deterministic, lexical)
                }
            (BASE / "RESULTS" / f"{name}_{run_id}.json").write_text(
                json.dumps(aggregate_result, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            combined.extend(measured)
        except Exception as exc:
            entry["status"] = "FAILED"
            entry["error"] = f"{type(exc).__name__}: {exc}"
        manifest["experiments"][name] = entry
    manifest["summary"] = {
        "completed": sum(1 for e in manifest["experiments"].values() if e["status"] == "COMPLETED"),
        "failed": sum(1 for e in manifest["experiments"].values() if e["status"] == "FAILED"),
        "observations": len(combined),
    }
    (BASE / "RUNS" / f"{run_id}.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (BASE / "RESULTS" / f"all_{run_id}.json").write_text(
        json.dumps({"run_id": run_id, "observations": combined}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Run {run_id}: {manifest['summary']}")
    return 0 if manifest["summary"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
