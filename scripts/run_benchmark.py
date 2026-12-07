"""Run all synthetic benchmarks and write machine-readable JSON."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import Settings  # noqa: E402
from app.evaluation.benchmark import run_all_benchmarks  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Cognitive MMU benchmark runner")
    parser.add_argument("--out", default="data/benchmark_results.json")
    args = parser.parse_args()
    settings = Settings.from_env()
    results = run_all_benchmarks(settings)
    output = Path(args.out).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nResults written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
