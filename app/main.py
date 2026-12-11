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

    memory = sub.add_parser("memory", help="Inspect or control memory")
    memory.add_argument(
        "action", nargs="?", choices=[
            "predict", "prefetch", "graph", "stats", "events", "consolidate",
            "candidates", "episodic", "semantic", "procedural", "conflicts",
            "lineage", "snapshot", "rollback", "audit", "benchmark",
        ],
        help="Optional memory action",
    )
    memory.add_argument("value", nargs="?", help="Task text or page id for the action")

    runtime = sub.add_parser("runtime", help="Unified v1.0 runtime")
    runtime.add_argument(
        "action",
        choices=[
            "status", "store", "retrieve", "verify", "inspect",
            "migrate", "benchmark", "examples",
        ],
    )
    runtime.add_argument("value", nargs="?", help="Content, query or memory id")
    runtime.add_argument("--config", default=None, help="Runtime config file")

    integrity = sub.add_parser("integrity", help="Memory integrity and verification")
    integrity.add_argument(
        "action",
        choices=[
            "status", "verify", "inspect", "retrieve", "quarantine",
            "restore", "drift", "schedule", "benchmark",
        ],
    )
    integrity.add_argument("value", nargs="?", help="Memory id, query or claim")
    integrity.add_argument("--policy", default="balanced", help="Trust retrieval policy")

    distributed = sub.add_parser("distributed", help="Distributed memory fabric")
    distributed.add_argument(
        "action",
        choices=[
            "status", "agents", "publish", "share", "search", "sync",
            "conflicts", "demo", "benchmark",
        ],
    )
    distributed.add_argument("value", nargs="?", help="Query, memory id or agent id")
    distributed.add_argument("--agent", default="agent_a", help="Agent id")
    distributed.add_argument("--namespace", default="team_shared", help="Namespace id")

    multimodal = sub.add_parser("multimodal", help="Inspect multimodal memory")
    multimodal.add_argument(
        "action",
        choices=[
            "status", "ingest", "assets", "search", "search-video",
            "timeline", "evidence", "benchmark",
        ],
    )
    multimodal.add_argument("value", nargs="?", help="Path, query or id")
    multimodal.add_argument("--tier", default="", help="Unused compatibility flag")

    cognitive = sub.add_parser("cognitive", help="Inspect governed cognitive memory")
    cognitive.add_argument(
        "action",
        choices=[
            "status", "memory-health", "policy-status", "policy-inspect",
            "policy-compare", "memory-utility", "telemetry-stats",
            "benchmark-run", "experiment-replay", "policy-rollback",
        ],
    )
    cognitive.add_argument("value", nargs="?", help="Decision id, policy version or memory id")

    bench = sub.add_parser("benchmark", help="Run synthetic benchmarks")
    bench.add_argument("--out", default=None, help="Output JSON path")
    bench.add_argument(
        "--mode", choices=["demand", "conservative", "aggressive", "all"],
        default="all", help="Predictive paging mode(s) to benchmark",
    )

    kv = sub.add_parser("kv", help="Inspect execution (KV) memory")
    kv.add_argument(
        "action",
        choices=[
            "status", "capabilities", "list", "inspect", "validate",
            "offload", "restore", "statistics", "benchmark",
        ],
    )
    kv.add_argument("address", nargs="?", help="Virtual cache address")
    kv.add_argument("--tier", default="cpu", help="Destination tier for offload/restore")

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
            "predictions": result.predictions,
            "prefetch_statistics": result.prefetch_statistics,
            "latency_breakdown_ms": {
                k: round(v, 3) for k, v in result.latency_breakdown_ms.items()
            },
            "context_allocation": result.context_allocation,
            "source_pages": result.source_pages,
        },
        ensure_ascii=False,
        indent=2,
    ))
    return 0 if result.success else 1


def cmd_memory(system: CognitiveMMUSystem, action: str | None, value: str | None) -> int:
    manager = system.manager
    if not action:
        print(manager.format_status())
        if manager.last_allocation_report:
            print()
            print(manager.last_allocation_report["text"])
        return 0
    if action == "predict":
        if not value:
            print("usage: python -m app.main memory predict \"task text\"", file=sys.stderr)
            return 1
        representation = manager.planner.plan(value)
        manager.current_task_id = representation.task_id
        predictions = manager.predictor.predict_next_pages(
            representation, manager.active.keys(), session_id=manager.session_id
        )
        print(json.dumps(
            {
                "task": representation.to_dict(),
                "predictions": [p.to_dict() for p in predictions],
            },
            ensure_ascii=False, indent=2,
        ))
        return 0
    if action == "prefetch":
        if not value:
            print("usage: python -m app.main memory prefetch PAGE_000004", file=sys.stderr)
            return 1
        status = manager.prefetch_into_l2(
            value,
            {
                "reason": "manual_prefetch", "prediction_score": 1.0,
                "session_id": manager.session_id, "task_id": manager.current_task_id,
            },
        )
        print(json.dumps({"page_id": value, "status": status}, indent=2))
        return 0
    if action == "graph":
        if not value:
            print(json.dumps(manager.get_graph_statistics(), indent=2))
        else:
            print(json.dumps({
                "page_id": value,
                "neighbors": [r.to_dict() for r in manager.page_graph.get_related_pages(value)],
                "dependency_chain": manager.page_graph.get_dependency_chain(value),
                "lineage": manager.get_memory_lineage(value),
            }, indent=2, ensure_ascii=False))
        return 0
    if action == "stats":
        print(json.dumps({
            "cache": manager.get_cache_statistics(),
            "prefetch": manager.get_prefetch_statistics(),
            "learning": manager.get_learning_statistics(),
            "attention": manager.get_attention_capabilities(),
            "context_allocation": manager.last_allocation_report,
        }, indent=2, ensure_ascii=False))
        return 0
    controller = system.cognitive
    if action == "events":
        print(json.dumps(controller.events.query_events(limit=50), indent=2, ensure_ascii=False))
        return 0
    if action == "consolidate":
        print(json.dumps(controller.consolidate_memory(value or controller.task_id), indent=2, ensure_ascii=False))
        return 0
    if action == "candidates":
        print(json.dumps(controller.consolidation.candidates(), indent=2, ensure_ascii=False))
        return 0
    if action == "episodic":
        print(json.dumps(controller.episodic.list_episodes(), indent=2, ensure_ascii=False))
        return 0
    if action == "semantic":
        print(json.dumps(controller.semantic.list_facts(), indent=2, ensure_ascii=False))
        return 0
    if action == "procedural":
        print(json.dumps(controller.procedural.list_procedures(), indent=2, ensure_ascii=False))
        return 0
    if action == "conflicts":
        print(json.dumps(controller.conflict.get_conflict_history(), indent=2, ensure_ascii=False))
        return 0
    if action == "lineage":
        if not value:
            print("usage: python -m app.main memory lineage MEMORY_ID", file=sys.stderr)
            return 1
        print(json.dumps(controller.lineage.get_lineage(value), indent=2, ensure_ascii=False))
        return 0
    if action == "snapshot":
        print(json.dumps(controller.snapshots.create_snapshot("cli"), indent=2))
        return 0
    if action == "rollback":
        if not value:
            print("usage: python -m app.main memory rollback SNAPSHOT_ID", file=sys.stderr)
            return 1
        print(json.dumps({"restored": controller.snapshots.restore_snapshot(value)}, indent=2))
        return 0
    if action == "audit":
        print(json.dumps(system.store.rows("audit_events", order="id DESC", limit=100), indent=2, ensure_ascii=False))
        return 0
    if action == "benchmark":
        from .evaluation.memory_benchmark import run_all_memory_benchmarks

        print(json.dumps(run_all_memory_benchmarks(system.settings, system.store), indent=2, ensure_ascii=False))
        return 0
    return 1


def cmd_runtime(system: CognitiveMMUSystem, action: str, value: str | None, config: str | None) -> int:
    from .runtime.sync import CognitiveRuntimeSync

    if action == "benchmark":
        from .runtime.benchmark import run_release_benchmark

        print(json.dumps(run_release_benchmark(), indent=2, ensure_ascii=False))
        return 0
    if action == "examples":
        from .runtime.examples import EXAMPLES

        print(json.dumps(
            {name: example() for name, example in EXAMPLES.items()},
            indent=2, ensure_ascii=False,
        ))
        return 0
    runtime = CognitiveRuntimeSync(config) if config else CognitiveRuntimeSync()
    runtime.initialize()
    try:
        if action == "status":
            print(json.dumps(runtime.status(), indent=2, ensure_ascii=False))
        elif action == "store":
            if not value:
                print("usage: python -m app.main runtime store CONTENT", file=sys.stderr)
                return 1
            print(json.dumps(runtime.store(value), indent=2))
        elif action == "retrieve":
            if not value:
                print("usage: python -m app.main runtime retrieve QUERY", file=sys.stderr)
                return 1
            print(json.dumps(runtime.retrieve(value), indent=2, ensure_ascii=False))
        elif action == "verify":
            if not value:
                print("usage: python -m app.main runtime verify MEMORY_ID", file=sys.stderr)
                return 1
            print(json.dumps(runtime.verify(value), indent=2, ensure_ascii=False))
        elif action == "inspect":
            if not value:
                print("usage: python -m app.main runtime inspect MEMORY_ID", file=sys.stderr)
                return 1
            print(json.dumps(runtime.runtime.system.integrity.inspector.inspect(value), indent=2, ensure_ascii=False))
        elif action == "migrate":
            print(json.dumps({"migrated": runtime.runtime.unified.migrate_from_v09()}, indent=2))
        else:
            return 1
    finally:
        runtime.shutdown()
    return 0


def cmd_integrity(
    system: CognitiveMMUSystem, action: str, value: str | None, policy: str
) -> int:
    controller = system.integrity
    if action == "status":
        print(controller.format_status())
        return 0
    if action == "benchmark":
        from .evaluation.integrity_benchmark import run_all_integrity_benchmarks

        print(json.dumps(run_all_integrity_benchmarks(system.settings), indent=2, ensure_ascii=False))
        return 0
    if not value:
        print("usage: python -m app.main integrity VERB VALUE", file=sys.stderr)
        return 1
    if action == "verify":
        print(json.dumps(controller.verify(value), indent=2, ensure_ascii=False))
        return 0
    if action == "inspect":
        result = controller.inspector.inspect(value)
        if not result:
            print(f"Unknown memory: {value}", file=sys.stderr)
            return 1
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    if action == "retrieve":
        print(json.dumps(controller.retrieve(value, policy), indent=2, ensure_ascii=False))
        return 0
    if action == "quarantine":
        print(json.dumps({"quarantined": controller.quarantine(value, "operator request")}, indent=2))
        return 0
    if action == "restore":
        print(json.dumps({"restored": controller.restore(value)}, indent=2))
        return 0
    if action == "drift":
        print(json.dumps(controller.detect_drift(value.split("|")[0], value), indent=2, ensure_ascii=False))
        return 0
    if action == "schedule":
        print(json.dumps(controller.schedule_revalidation(value), indent=2))
        return 0
    return 1


def cmd_distributed(
    system: CognitiveMMUSystem, action: str, value: str | None,
    agent: str, namespace: str,
) -> int:
    fabric = system.fabric
    if action == "status":
        print(fabric.format_status())
        return 0
    if action == "agents":
        print(json.dumps([a.to_dict() for a in fabric.registry.list_agents()] if hasattr(fabric.registry, "list_agents") else
                         system.store.rows("dist_agents", limit=100), indent=2))
        return 0
    if action == "publish":
        if not value:
            print("usage: python -m app.main distributed publish 'content' --namespace team", file=sys.stderr)
            return 1
        print(json.dumps(fabric.publish(namespace, agent, value, value[:80]), indent=2))
        return 0
    if action == "share":
        if not value:
            print("usage: python -m app.main distributed share MEMORY_ID --agent TARGET", file=sys.stderr)
            return 1
        print(json.dumps(fabric.exchange(
            "SHARE_MEMORY", value, agent, destination_scope=namespace, to_agent_id=agent
        ), indent=2))
        return 0
    if action == "search":
        if not value:
            print("usage: python -m app.main distributed search 'query'", file=sys.stderr)
            return 1
        print(json.dumps(fabric.search(value, agent), indent=2, ensure_ascii=False))
        return 0
    if action == "sync":
        if not value:
            print("usage: python -m app.main distributed sync MEMORY_ID --agent TARGET", file=sys.stderr)
            return 1
        print(json.dumps(fabric.sync.sync_memory(value, agent), indent=2))
        return 0
    if action == "conflicts":
        print(json.dumps(fabric.conflicts.list_conflicts(), indent=2, ensure_ascii=False))
        return 0
    if action == "demo":
        from .distributed.demo import run_three_agent_demo

        print(json.dumps(run_three_agent_demo(system.settings, system.store), indent=2, ensure_ascii=False))
        return 0
    if action == "benchmark":
        from .evaluation.distributed_benchmark import run_all_distributed_benchmarks

        print(json.dumps(run_all_distributed_benchmarks(system.settings), indent=2, ensure_ascii=False))
        return 0
    return 1


def cmd_multimodal(system: CognitiveMMUSystem, action: str, value: str | None) -> int:
    controller = system.multimodal
    if action == "status":
        print(controller.format_status())
        return 0
    if action == "assets":
        print(json.dumps(
            [{k: v for k, v in a.items() if k != "storage_location"}
             for a in controller.assets.list_assets()],
            indent=2, ensure_ascii=False,
        ))
        return 0
    if action == "ingest":
        if not value:
            print("usage: python -m app.main multimodal ingest ./media", file=sys.stderr)
            return 1
        source = Path(value)
        paths = sorted(p for p in source.rglob("*") if p.is_file()) if source.is_dir() else [source]
        for path in paths:
            try:
                result = controller.ingest(path.read_bytes(), path.name)
                print(json.dumps({
                    "asset_id": result["asset"]["asset_id"],
                    "evidence_units": len(result["evidence_units"]),
                }))
            except Exception as exc:
                print(f"SKIPPED {path.name}: {exc}", file=sys.stderr)
        return 0
    if action in {"search", "search-video"}:
        if not value:
            print("usage: python -m app.main multimodal search 'query'", file=sys.stderr)
            return 1
        if action == "search-video":
            results = controller.retrieval.search_by_video(value)
        else:
            results = controller.retrieval.search_cross_modal(value)
        print(json.dumps([r.to_dict() for r in results], indent=2, ensure_ascii=False))
        return 0
    if action == "timeline":
        if not value:
            print("usage: python -m app.main multimodal timeline ASSET_ID", file=sys.stderr)
            return 1
        print(json.dumps(controller.timeline(value), indent=2, ensure_ascii=False))
        return 0
    if action == "evidence":
        if not value:
            print("usage: python -m app.main multimodal evidence EVIDENCE_ID", file=sys.stderr)
            return 1
        print(json.dumps(controller.lineage(value), indent=2, ensure_ascii=False))
        return 0
    if action == "benchmark":
        from .evaluation.multimodal_benchmark import run_all_multimodal_benchmarks

        result = run_all_multimodal_benchmarks(system.settings)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    return 1


def cmd_cognitive(system: CognitiveMMUSystem, action: str, value: str | None) -> int:
    controller = system.cognitive
    if action == "status":
        print(controller.format_status())
        return 0
    if action == "memory-health":
        print(json.dumps(controller.get_memory_health(), indent=2, ensure_ascii=False))
        return 0
    adaptive = system.adaptive
    if action == "policy-status":
        print(json.dumps(adaptive.status(), indent=2, ensure_ascii=False))
        return 0
    if action == "policy-inspect":
        if not value:
            print("usage: python -m app.main cognitive policy-inspect DECISION_ID", file=sys.stderr)
            return 1
        print(adaptive.explain(value))
        return 0
    if action == "policy-compare":
        from .adaptive.experiments import ExperimentEngine

        engine = ExperimentEngine(adaptive.store, adaptive.settings)
        print(json.dumps(engine.compare_policies(seed=7, trials=2), indent=2))
        return 0
    if action == "memory-utility":
        memory_id = value or "MEMORY_000001"
        print(json.dumps(
            adaptive.score(
                memory_id,
                {
                    "access_popularity": 0.8, "semantic_relevance": 0.9,
                    "task_contribution": 0.7, "evidence_reliability": 1.0,
                    "resource_efficiency": 0.6,
                },
            ), indent=2,
        ))
        return 0
    if action == "telemetry-stats":
        print(json.dumps(adaptive.telemetry.stats(), indent=2))
        return 0
    if action == "benchmark-run":
        from .evaluation.adaptive_benchmark import run_all_adaptive_benchmarks

        print(json.dumps(run_all_adaptive_benchmarks(adaptive.settings, adaptive.store), indent=2, ensure_ascii=False))
        return 0
    if action == "experiment-replay":
        from .adaptive.experiments import ExperimentEngine

        engine = ExperimentEngine(adaptive.store, adaptive.settings)
        print(json.dumps(engine.list_experiments(), indent=2, ensure_ascii=False))
        return 0
    if action == "policy-rollback":
        if not value:
            print("usage: python -m app.main cognitive policy-rollback VERSION", file=sys.stderr)
            return 1
        print(json.dumps({"rolled_back": adaptive.rollback(value)}, indent=2))
        return 0
    return 1


def cmd_kv(system: CognitiveMMUSystem, action: str, address: str | None, tier: str) -> int:
    kv = system.kv
    if kv is None:
        print("KV cache subsystem is disabled (KV_CACHE_ENABLED=false)", file=sys.stderr)
        return 1
    if action == "status":
        print(kv.format_status())
        return 0
    if action == "capabilities":
        print(json.dumps(kv.capabilities(), indent=2))
        return 0
    if action == "list":
        print(json.dumps([h.to_dict() for h in kv.registry.list_objects()], indent=2))
        return 0
    if action == "statistics":
        print(json.dumps(kv.get_statistics(), indent=2))
        return 0
    if action == "benchmark":
        from .evaluation.cache_benchmark import run_all_cache_benchmarks

        result = run_all_cache_benchmarks(system.settings, system.store)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    if not address:
        print(f"usage: python -m app.main kv {action} CMMU_KV_000001", file=sys.stderr)
        return 1
    if action == "inspect":
        metadata = kv.registry.get_cache_metadata(address)
        if metadata is None:
            print(f"Unknown cache address: {address}", file=sys.stderr)
            return 1
        print(json.dumps(metadata, indent=2))
        return 0
    if action == "validate":
        print(json.dumps(kv.validate_reference(address), indent=2))
        return 0
    if action == "offload":
        result = asyncio.run(kv.offload(address, tier))
        print(json.dumps(result, indent=2))
        return 0 if result.get("status") == "completed" else 1
    if action == "restore":
        result = asyncio.run(kv.restore(address, tier))
        print(json.dumps(result, indent=2))
        return 0 if result.get("status") == "completed" else 1
    return 1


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
            return cmd_memory(system, args.action, args.value)
        if args.command == "kv":
            return cmd_kv(system, args.action, args.address, args.tier)
        if args.command == "cognitive":
            return cmd_cognitive(system, args.action, args.value)
        if args.command == "multimodal":
            return cmd_multimodal(system, args.action, args.value)
        if args.command == "distributed":
            return cmd_distributed(
                system, args.action, args.value, args.agent, args.namespace
            )
        if args.command == "integrity":
            return cmd_integrity(system, args.action, args.value, args.policy)
        if args.command == "runtime":
            return cmd_runtime(system, args.action, args.value, args.config)
        if args.command == "benchmark":
            from .evaluation.benchmark import run_all_benchmarks
            from .evaluation.benchmark_v2 import run_v2_benchmarks

            output: dict[str, Any] = run_all_benchmarks(settings=settings)
            output["predictive_benchmarks"] = run_v2_benchmarks(
                settings=settings, modes=args.mode
            )
            v2_report_path = settings.db_path.parent / "benchmark_v2_report.md"
            v2_report_path.parent.mkdir(parents=True, exist_ok=True)
            v2_report_path.write_text(
                output["predictive_benchmarks"]["report_markdown"], encoding="utf-8"
            )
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
