"""Run the v0.8 distributed-memory benchmark suite."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import Settings  # noqa: E402
from app.evaluation.distributed_benchmark import run_all_distributed_benchmarks  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Cognitive MMU distributed benchmarks")
    parser.add_argument("--out", default="data/distributed_benchmark_results.json")
    args = parser.parse_args()
    result = run_all_distributed_benchmarks(Settings.from_env())
    output = Path(args.out).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    report = output.parent / "distributed_benchmark_report.md"
    report.write_text(result["report_markdown"], encoding="utf-8")
    print(f"Results: {output}\nReport: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
