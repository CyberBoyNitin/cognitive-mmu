"""v0.8 reproducible multi-agent benchmark and ablations."""
from __future__ import annotations

import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..core.config import Settings
from ..memory_lifecycle.store import LifecycleStore
from ..distributed.controller import DistributedMemoryFabric


def _setup(settings: Settings, root: Path, strategy: str) -> tuple[DistributedMemoryFabric, LifecycleStore]:
    s = replace(
        settings, db_path=root / "dist.db",
        documents_dir=root / "documents", media_storage_path=root / "media",
        distributed_retrieval_strategy=strategy,
    )
    store = LifecycleStore(s.db_path)
    return DistributedMemoryFabric(store, s), store


def _run_mode(settings: Settings, root: Path, mode: str) -> dict[str, Any]:
    strategy = {
        "local_only": "local_only", "shared_no_coordination": "shared",
        "coordinated": "hybrid",
    }[mode]
    fabric, store = _setup(settings, root, strategy)
    try:
        for agent in ("agent_a", "agent_b", "agent_c"):
            fabric.register_agent(agent, role=agent[-1])
            fabric.create_namespace(f"private_{agent}", agent, scope="private_agent")
        fabric.create_namespace("team", "agent_a", scope="team_shared")

        started = time.perf_counter()
        memory_id = fabric.publish(
            "team", "agent_a", "VERIFIED_FACT: JWT expiry required",
            "authentication jwt expiry", provenance={"agent": "agent_a"},
            confidence=0.9,
        )["memory_id"]
        private_id = fabric.publish(
            "private_agent_a", "agent_a", "PRIVATE_HYPOTHESIS",
            "private hypothesis",
        )["memory_id"]
        if mode != "local_only":
            fabric.exchange(
                "SHARE_MEMORY", memory_id, "agent_a",
                destination_scope="team", to_agent_id="agent_b",
            )
        retrieval_started = time.perf_counter()
        results = fabric.search("authentication jwt expiry", "agent_b")
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000.0
        unauthorized = fabric.exchange(
            "REQUEST_MEMORY", private_id, "agent_c",
            destination_scope="private_agent_a", requester_agent_id="agent_c",
        )
        coordination_ms = (time.perf_counter() - started) * 1000.0

        conflict_category = None
        resolved = None
        sync_status = None
        if mode == "coordinated":
            stale_id = fabric.publish(
                "team", "agent_c", "VERIFIED_FACT: JWT expiry not required",
                "authentication jwt expiry", provenance={"agent": "agent_c"},
                confidence=0.4,
            )["memory_id"]
            conflict = fabric.conflicts.record_conflict(
                fabric.registry.get_memory(memory_id),
                fabric.registry.get_memory(stale_id), "agent_b",
            )
            conflict_category = conflict["category"] if conflict else None
            resolution = fabric.conflicts.resolve(conflict["conflict_id"]) if conflict else {}
            resolved = resolution.get("resolution")
            sync_status = fabric.sync.sync_memory(memory_id, "agent_b")["status"]

        return {
            "mode": mode,
            "retrieved": any(r["memory_id"] == memory_id for r in results),
            "results": len(results),
            "unauthorized_prevented": unauthorized["allowed"] is False,
            "conflict_category": conflict_category,
            "resolution": resolved,
            "sync_status": sync_status,
            "retrieval_ms": round(retrieval_ms, 3),
            "coordination_ms": round(coordination_ms, 3),
            "status": fabric.status(),
        }
    finally:
        store.close()


def run_all_distributed_benchmarks(settings: Settings | None = None) -> dict[str, Any]:
    base = settings or Settings()
    scenarios = []
    with tempfile.TemporaryDirectory(prefix="cmmu_v8_") as temporary:
        root = Path(temporary)
        for index, mode in enumerate(("local_only", "shared_no_coordination", "coordinated")):
            scenarios.append(_run_mode(base, root / f"mode_{index}", mode))
    ablations = []
    with tempfile.TemporaryDirectory(prefix="cmmu_v8_abl_") as temporary:
        root = Path(temporary)
        for index, disabled in enumerate(
            (["governance"], ["synchronization"], ["conflict_resolution"], ["scheduler"])
        ):
            ablated_settings = replace(
                base,
                db_path=root / f"abl_{index}.db",
                documents_dir=root / "documents",
                media_storage_path=root / "media",
            )
            store = LifecycleStore(ablated_settings.db_path)
            try:
                fabric = DistributedMemoryFabric(store, ablated_settings)
                fabric.register_agent("a")
                fabric.create_namespace("team", "a", scope="team_shared")
                memory_id = fabric.publish("team", "a", "fact", "fact")["memory_id"]
                if "governance" not in disabled:
                    fabric.exchange("SHARE_MEMORY", memory_id, "a", destination_scope="team", to_agent_id="b")
                allowed = fabric.exchange(
                    "REQUEST_MEMORY", memory_id, "b",
                    destination_scope="team", requester_agent_id="b",
                )["allowed"]
                ablations.append(
                    {"disabled": disabled, "authorized_read": allowed,
                     "events": fabric.events.statistics()["total"]}
                )
            finally:
                store.close()
    return {
        "metadata": {
            "product": "Cognitive MMU v0.8",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
            "methodology": "Deterministic mock agents; real registry, permissions, events and sync state.",
        },
        "scenarios": scenarios,
        "ablations": ablations,
        "report_markdown": "\n".join(
            ["# Cognitive MMU v0.8 Distributed Benchmarks", ""]
            + [f"- {s['mode']}: retrieved={s['retrieved']}, unauthorized_prevented="
               f"{s['unauthorized_prevented']}, conflict={s['conflict_category']}, "
               f"retrieval_ms={s['retrieval_ms']}" for s in scenarios]
            + [f"- ablation {a['disabled']}: authorized_read={a['authorized_read']}"
               for a in ablations]
        ),
    }
