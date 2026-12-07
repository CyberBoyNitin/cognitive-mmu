"""CLI and local server entry point for Cognitive MMU v0.1."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from .api.routes import create_app
from .core.config import Settings
from .system import CognitiveMMUSystem


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cognitive-mmu", description="Semantic Virtual Memory for LLM inference")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Ingest a file or directory")
    ingest.add_argument("path")

    chat = sub.add_parser("chat", help="Run one inference task")
    chat.add_argument("task")
    chat.add_argument("--rounds", type=int, default=None)

    sub.add_parser("memory", help="Print the memory-state report")

    bench = sub.add_parser("benchmark", help="Run synthetic benchmarks")
    bench.add_argument("--out", default=None, help="Output JSON path")

    serve = sub.add_parser("serve", help="Start the local FastAPI server")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def cmd_ingest(system: CognitiveMMUSystem, path: str) -> int:
    target = Path(path).expanduser().resolve()
    paths = sorted(p for p in target.rglob("*") if p.is_file()) if target.is_dir() else [target]
    if not paths:
        print(f"No files found under {target}")
        return 1
    for file_path in paths:
        try:
            result = system.manager.ingest_file(file_path)
            print(json.dumps(result.to_dict(), ensure_ascii=False))
        except Exception as exc:  # keep ingesting other files after a failure
            print(f"SKIPPED {file_path.name}: {exc}", file=sys.stderr)
    print(system.manager.format_status())
    return 0


def cmd_chat(system: CognitiveMMUSystem, task: str, rounds: int | None) -> int:
    if rounds is not None:
        system.inference.settings.max_inference_rounds = rounds
    result = asyncio.run(system.inference.run(task))
    print(result.answer)
    print()
    print(json.dumps(
        {
            "success": result.success,
            "stop_reason": result.stop_reason,
            "rounds": result.rounds,
            "page_faults": result.page_faults,
            "context_tokens": result.context_tokens,
            "elapsed_ms": round(result.elapsed_ms, 3),
        },
        ensure_ascii=False,
        indent=2,
    ))
    return 0 if result.success else 1


def cmd_serve(system: CognitiveMMUSystem, host: str, port: int) -> int:
    import uvicorn

    app = create_app(system)
    uvicorn.run(app, host=host, port=port)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings.from_env()
    if args.command == "serve":
        system = CognitiveMMUSystem.create(settings)
        return cmd_serve(system, args.host, args.port)

    system = CognitiveMMUSystem.create(settings)
    try:
        if args.command == "ingest":
            return cmd_ingest(system, args.path)
        if args.command == "chat":
            return cmd_chat(system, args.task, args.rounds)
        if args.command == "memory":
            print(system.manager.format_status())
            return 0
        if args.command == "benchmark":
            from .evaluation.benchmark import run_all_benchmarks

            output: dict[str, Any] = run_all_benchmarks(settings=settings)
            out_path = Path(args.out) if args.out else settings.db_path.parent / "benchmark_results.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
            print(json.dumps(output, indent=2, ensure_ascii=False))
            print(f"\nSaved machine-readable results to {out_path}")
            return 0
    finally:
        system.close()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
