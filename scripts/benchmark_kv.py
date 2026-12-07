"""Run the v0.3 KV-cache benchmark suite and write JSON + markdown."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import Settings  # noqa: E402
from app.evaluation.cache_benchmark import run_all_cache_benchmarks  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Cognitive MMU KV cache benchmarks")
    parser.add_argument("--out", default="data/kv_benchmark_results.json")
    args = parser.parse_args()
    settings = Settings.from_env()
    result = run_all_cache_benchmarks(settings)
    output = Path(args.out).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    report = output.parent / "kv_benchmark_report.md"
    report.write_text(result["report_markdown"], encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nResults: {output}\nReport: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
