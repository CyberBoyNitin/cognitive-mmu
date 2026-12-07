"""v0.3 KV-cache benchmarks: real transfers, real prefill avoidance, honest labels."""
from __future__ import annotations

import asyncio
import json
import platform
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..core.config import Settings
from ..core.tokenizer import Tokenizer
from ..inference.cache_aware_runner import CacheAwareRunner
from ..kv.cache_manager import KVCacheManager
from ..kv.cache_manifest import CacheManifest
from ..kv.cache_types import StorageTier
from ..memory.page_store import PageStore
from .baseline_runner import run_exact_prefix_baseline
from .reports import build_cache_markdown

def _cuda_available() -> bool:
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _native_baseline_status() -> dict[str, Any]:
    from ..kv.adapters.lmcache_adapter import LMCacheAdapter
    from ..kv.adapters.vllm_adapter import VLLMAdapter

    status = {}
    for name, adapter in (
        ("vllm", VLLMAdapter(Settings())), ("lmcache", LMCacheAdapter(Settings()))
    ):
        caps = adapter.get_capabilities()
        status[name] = {
            "available": caps.runtime_version != "unavailable",
            "version": caps.runtime_version,
            "native_prefix_caching": caps.prefix_reuse,
            "measured_here": False,
            "reason": "runtime not installed; capability detection only"
            if caps.runtime_version == "unavailable" else "not benchmarked on this host",
        }
    return status


_MESSAGES = [
    {"role": "system", "content": "You are a benchmark assistant."},
    {"role": "user", "content": "Explain JWT authentication and token validation."},
]


def _setup(settings: Settings, store: PageStore) -> tuple[KVCacheManager, CacheAwareRunner]:
    kv = KVCacheManager(store, settings)
    runner = CacheAwareRunner(kv, Tokenizer(settings.tokenizer_backend, settings.tokenizer_model), settings)
    return kv, runner


def _register_one(kv: KVCacheManager, runner: CacheAwareRunner, session: str, task: str, messages=None):
    import asyncio

    return asyncio.run(runner.prepare(messages or _MESSAGES, [], session, task))


def run_scenario(
    settings: Settings, store: PageStore, scenario: str, trials: int = 2
) -> dict[str, Any]:
    started = time.perf_counter()
    if scenario == "memory_pressure":
        settings = replace(settings, kv_cpu_cache_bytes=512)
    kv, runner = _setup(settings, store)
    try:
        if scenario == "exact_prefix":
            result = run_exact_prefix_baseline(settings, store, trials=trials)
            return result
        if scenario == "baseline_comparison":
            managed = run_exact_prefix_baseline(settings, store, trials=trials)
            recompute = []
            for index in range(trials):
                started = time.perf_counter()
                # Direct adapter prefill with a unique key: no lookup, no reuse.
                manifest = runner.build_manifest(
                    token_ids=[index + 1] * 18,
                    position_ids=list(range(18)),
                    prompt_fingerprint=f"BASELINE_PROMPT_{index}",
                    session_id="BASELINE_SESSION",
                    tenant_id="default",
                )
                record = kv.adapter.prefill(
                    [index + 1] * 18, manifest, f"BASELINE_KEY_{index}_{time.time_ns()}"
                )
                recompute.append(
                    {
                        "prefill_tokens": record.get("prefill_tokens", 18),
                        "latency_ms": record.get("latency_ms", (time.perf_counter() - started) * 1000.0),
                    }
                )
            return {
                "scenario": "baseline_comparison",
                "cmu_managed": managed,
                "recompute_only": {
                    "trials": recompute,
                    "prefill_tokens_total": sum(r["prefill_tokens"] for r in recompute),
                    "latency_ms_total": round(sum(r["latency_ms"] for r in recompute), 3),
                },
                "note": "Recompute baseline performs direct adapter prefill with no cache lookup.",
            }
        if scenario == "long_horizon":
            outcomes = []
            messages = [
                {"role": "system", "content": "You are a long-horizon agent."},
                {"role": "user", "content": "Investigate the authentication failure."},
            ]
            for index in range(trials + 2):
                execution = asyncio.run(
                    runner.prepare(messages, ["PAGE_000001"], "LH_SESSION", f"LH_TASK_{index}")
                )
                outcomes.append(execution.to_dict())
                messages.append(
                    {"role": "assistant", "content": f"Continuing investigation step {index}."}
                )
                if index == 0:
                    prefetch = asyncio.run(
                        kv.prefetch_caches(
                            ["PAGE_000001"], active_manifest=None,
                            benefit_by_page={"PAGE_000001": 0.9},
                        )
                    )
                else:
                    prefetch = []
            return {
                "scenario": "long_horizon",
                "turns": outcomes,
                "cache_hits": sum(1 for o in outcomes if o["cache_hit"]),
                "prefill_tokens_total": sum(o["prefill_tokens"] for o in outcomes),
                "prefill_tokens_avoided": sum(o["prefill_tokens_avoided"] for o in outcomes),
                "predictive_kv_prefetch": prefetch,
            }
        if scenario == "hierarchy":
            execution = _register_one(kv, runner, "H_SESSION", "H_TASK")
            address = execution.cache_address
            offload_cpu = None
            restore_gpu = None
            offload_nvme = None
            restore_cpu = None
            if settings.kv_cpu_offload_enabled:
                offload_cpu = __import__("asyncio").run(kv.offload(address, "L2_CPU"))
                restore_gpu = __import__("asyncio").run(kv.restore(address, "L1_GPU"))
            if settings.kv_nvme_offload_enabled:
                offload_nvme = __import__("asyncio").run(kv.offload(address, "L3_NVME"))
                restore_cpu = __import__("asyncio").run(kv.restore(address, "L2_CPU"))
            return {
                "scenario": "hierarchy",
                "cache_address": address,
                "byte_size": execution.byte_size,
                "gpu_to_cpu": offload_cpu,
                "cpu_to_gpu": restore_gpu,
                "cpu_to_nvme": offload_nvme,
                "nvme_to_cpu": restore_cpu,
                "transfers": kv.get_transfers(20),
                "status": kv.get_status()["tiers"],
                "simulated_tiers": [
                    t.value for t in (StorageTier.GPU,) if kv.gpu_capacity_is_simulated
                ],
            }
        if scenario == "semantic_materialization":
            first = _register_one(kv, runner, "SESSION_A", "TASK_1")
            same = _register_one(kv, runner, "SESSION_A", "TASK_2")
            other_session = _register_one(kv, runner, "SESSION_B", "TASK_3")
            changed = _register_one(
                kv, runner, "SESSION_A", "TASK_4",
                [
                    {"role": "system", "content": "You are a different assistant."},
                    _MESSAGES[1],
                ],
            )
            return {
                "scenario": "semantic_materialization",
                "identical_context_hit": same.cache_hit,
                "different_session_hit": other_session.cache_hit,
                "changed_prefix_hit": changed.cache_hit,
                "cache_addresses": [first.cache_address, same.cache_address,
                                    other_session.cache_address, changed.cache_address],
                "note": "Only exact token prefixes with compatible manifests are reused.",
            }
        if scenario == "integrity":
            execution = _register_one(kv, runner, "I_SESSION", "I_TASK")
            address = execution.cache_address
            path = kv.storages[StorageTier.NVME]._path(address)
            path.parent.mkdir(parents=True, exist_ok=True)
            kv.storages[StorageTier.NVME].put(
                address,
                (f"{address}".encode("utf-8")) * 8,
                kv.registry.get_manifest(address),
            )
            original = path.read_bytes()
            path.write_bytes(original[:-4])  # partial write
            before = kv.validate_reference(address)
            restore = __import__("asyncio").run(kv.restore(address, "L2_CPU"))
            recompute = _register_one(kv, runner, "I_SESSION", "I_TASK_2")
            manifest = kv.registry.get_manifest(address)
            shifted = None
            if manifest is not None:
                shifted = replace(manifest, position_start=10, position_end=20)
                shifted_verdict = kv.validator.validate(shifted, manifest).to_dict()
            else:
                shifted_verdict = {"result": "unknown"}
            return {
                "scenario": "integrity",
                "partial_write_rejected": restore.get("status") == "failed"
                or before["valid"] is False,
                "restore_status": restore.get("status"),
                "safe_recompute_status": recompute.status,
                "position_verdict": shifted_verdict,
                "recovered_files": kv.recovery_report,
            }
        if scenario == "memory_pressure":
            decisions = []
            for index in range(trials + 4):
                execution = _register_one(
                    kv, runner, "P_SESSION", f"P_TASK_{index}",
                    [{"role": "user", "content": f"unique prompt {index} alpha beta gamma"}],
                )
                offload = __import__("asyncio").run(kv.offload(execution.cache_address, "L2_CPU"))
                decisions.append(
                    {
                        "cache_address": execution.cache_address,
                        "offload_status": offload.get("status"),
                        "value": kv.residency.calculate_cache_value(
                            kv.registry.get_handle(execution.cache_address)
                        )[0],
                    }
                )
            handles = [h for h in kv.registry.list_objects() if h]
            victim = kv.residency.select_cache_eviction_candidate(
                handles, protected=set(kv.lifecycle.pinned)
            )
            return {
                "scenario": "memory_pressure",
                "decisions": decisions,
                "cpu_used_bytes": kv.storages[StorageTier.CPU].size_bytes(),
                "cpu_capacity_bytes": settings.kv_cpu_cache_bytes,
                "admission_rejections": sum(
                    1 for d in decisions if d["offload_status"] in {"failed", "rejected"}
                ),
                "eviction_candidate": victim.to_dict() if victim else None,
            }
        return {"scenario": scenario, "error": "unknown scenario"}
    finally:
        kv.shutdown()


def run_all_cache_benchmarks(settings: Settings, store: PageStore | None = None) -> dict[str, Any]:
    """Run all scenarios in isolated temporary storage directories."""
    results = []
    for scenario in (
        "exact_prefix", "baseline_comparison", "hierarchy",
        "semantic_materialization", "long_horizon", "integrity", "memory_pressure",
    ):
        with tempfile.TemporaryDirectory(prefix="cmmu_kv_v3_") as temporary:
            root = Path(temporary)
            scenario_settings = replace(
                settings,
                db_path=root / f"{scenario}.db",
                documents_dir=root / "documents",
                kv_nvme_path=root / "kv_cache",
                kv_nvme_offload_enabled=True,
                kv_allow_cross_session_reuse=False,
            )
            scenario_store = PageStore(scenario_settings.db_path)
            try:
                result = run_scenario(scenario_settings, scenario_store, scenario, trials=3)
            finally:
                scenario_store.close()
            results.append(result)
    report = {
        "metadata": {
            "product": "Cognitive MMU v0.3",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
            "methodology": (
                "Deterministic mock adapter: real byte accounting, file-backed NVMe, "
                "real lifecycle transitions. Simulated GPU timing is never reported "
                "as hardware latency."
            ),
            "runtime": settings.kv_runtime,
            "hardware": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "cuda_available": _cuda_available(),
                "source": "detected locally; no GPU capacity is invented",
            },
            "native_baselines": _native_baseline_status(),
        },
        "scenarios": results,
    }
    report["report_markdown"] = build_cache_markdown(report)
    return report
