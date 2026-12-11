"""Run v0.7 adaptive memory benchmarks and write JSON + markdown."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import Settings  # noqa: E402
from app.evaluation.adaptive_benchmark import run_all_adaptive_benchmarks  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Cognitive MMU adaptive benchmarks")
    parser.add_argument("--out", default="data/adaptive_benchmark_results.json")
    args = parser.parse_args()
    result = run_all_adaptive_benchmarks(Settings.from_env())
    output = Path(args.out).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    report = output.parent / "adaptive_benchmark_report.md"
    report.write_text(result["report_markdown"], encoding="utf-8")
    print(f"Results: {output}\nReport: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
