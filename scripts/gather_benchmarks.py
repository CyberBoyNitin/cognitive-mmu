"""Gather every benchmark JSON result into a single file."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.evaluation.aggregate_benchmarks import gather_all_results  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate Cognitive MMU benchmark results")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", default="data/all_benchmark_results.json")
    args = parser.parse_args()
    result = gather_all_results(Path(args.data_dir))
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {result['summary']['result_count']} results from "
          f"{result['summary']['suite_count']} suites to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
