"""Run v0.1 + v0.2 benchmarks and write machine-readable/human-readable reports."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import Settings  # noqa: E402
from app.evaluation.benchmark import run_all_benchmarks  # noqa: E402
from app.evaluation.benchmark_v2 import run_v2_benchmarks  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Cognitive MMU benchmark runner")
    parser.add_argument("--out", default="data/benchmark_results.json")
    parser.add_argument(
        "--mode", choices=["demand", "conservative", "aggressive", "all"], default="all"
    )
    args = parser.parse_args()
    settings = Settings.from_env()
    results = run_all_benchmarks(settings)
    results["predictive_benchmarks"] = run_v2_benchmarks(settings, modes=args.mode)
    output = Path(args.out).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    report = output.parent / "benchmark_v2_report.md"
    report.write_text(
        results["predictive_benchmarks"]["report_markdown"], encoding="utf-8"
    )
    print(json.dumps(results["predictive_benchmarks"], indent=2, ensure_ascii=False))
    print(f"\nResults: {output}\nReport: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
