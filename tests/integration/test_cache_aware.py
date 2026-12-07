from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from app.core.config import Settings
from app.core.tokenizer import Tokenizer
from app.evaluation.correctness_tests import base_manifest
from app.inference.cache_aware_runner import CacheAwareRunner
from app.inference.inference_loop import InferenceLoop
from app.inference.mock_model import MockModel
from app.kv.adapters.lmcache_adapter import LMCacheAdapter
from app.kv.adapters.vllm_adapter import VLLMAdapter
from app.kv.cache_manager import KVCacheManager
from app.kv.compatibility_validator import CompatibilityValidator
from app.memory.page_store import PageStore
from app.system import CognitiveMMUSystem

MESSAGES = [
    {"role": "system", "content": "You are a test assistant."},
    {"role": "user", "content": "Explain cache virtualization."},
]


@pytest.fixture
def kv_env(tmp_path):
    settings = replace(
        Settings(), db_path=tmp_path / "kv.db", documents_dir=tmp_path / "documents",
        kv_nvme_path=tmp_path / "nvme",
    )
    store = PageStore(settings.db_path)
    kv = KVCacheManager(store, settings)
    runner = CacheAwareRunner(kv, Tokenizer(settings.tokenizer_backend, settings.tokenizer_model), settings)
    try:
        yield kv, runner, store, settings
    finally:
        kv.shutdown()
        store.close()


def test_exact_prefix_cache_hit(kv_env) -> None:
    kv, runner, _, _ = kv_env
    first = asyncio.run(runner.prepare(MESSAGES, [], "S1", "T1"))
    second = asyncio.run(runner.prepare(MESSAGES, [], "S1", "T2"))
    assert first.status == "prefill_computed"
    assert second.cache_hit and second.prefill_tokens_avoided == first.prefill_tokens
    assert kv.get_events("KV_CACHE_HIT")


def test_changed_prefix_and_session_miss(kv_env) -> None:
    kv, runner, _, _ = kv_env
    first = asyncio.run(runner.prepare(MESSAGES, [], "S1", "T1"))
    changed = asyncio.run(
        runner.prepare(
            [{"role": "system", "content": "Different assistant."}, MESSAGES[1]],
            [], "S1", "T2",
        )
    )
    other = asyncio.run(runner.prepare(MESSAGES, [], "S2", "T3"))
    assert not changed.cache_hit and not other.cache_hit
    assert first.cache_address != changed.cache_address


def test_vllm_and_lmcache_capability_detection() -> None:
    for adapter in (VLLMAdapter(Settings()), LMCacheAdapter(Settings())):
        caps = adapter.get_capabilities()
        assert caps.runtime in {"vllm", "lmcache"}
        assert isinstance(caps.notes, list)
        assert caps.arbitrary_block_relocation is False


def test_inference_loop_records_execution_and_page_faults() -> None:
    system = CognitiveMMUSystem.create(replace(Settings(), kv_cache_enabled=True))
    try:
        page_id = system.manager.allocate_page(
            ("Execution aware token validation alpha beta.\n" * 20), "exec.txt"
        ).pages[0].page_id
        model = MockModel.from_fetch_plan([page_id], "done")
        result = asyncio.run(
            InferenceLoop(
                system.manager, model, system.settings, cache_runner=system.cache_runner
            ).run("task")
        )
        assert result.success
        assert result.execution_results
        assert all(t <= system.settings.max_l1_tokens for t in result.context_tokens)
        assert any(f["page_id"] == page_id for f in result.page_faults)
    finally:
        system.close()


def test_transformers_in_process_reuse(tmp_path) -> None:
    transformers = pytest.importorskip("transformers")
    from app.kv.adapters.transformers_adapter import TransformersAdapter

    settings = replace(
        Settings(),
        kv_runtime="transformers",
        transformers_model="sshleifer/tiny-gpt2",
        db_path=tmp_path / "t.db",
        documents_dir=tmp_path / "documents",
    )
    adapter = TransformersAdapter(settings)
    caps = adapter.get_capabilities()
    if not caps.in_process_reuse:
        pytest.skip("transformers backend unavailable")
    manifest = adapter.build_manifest(
        token_ids=[1, 2, 3, 4], session_id="S1",
        prompt_fingerprint="p", token_fingerprint="t", prefix_fingerprint="pfx",
    )
    key = "KEY_TRANSFORMERS_TEST"
    first = adapter.prefill([1, 2, 3, 4], manifest, key)
    continuation = adapter.continue_from(key, [5])
    assert first["status"] == "prefilled"
    assert continuation["status"] == "continued_from_cache"
    assert continuation["prefill_tokens_avoided"] == 4
    assert adapter.lookup_prefix(key) is not None
    assert caps.cpu_offloading is True
    assert adapter.offload_cache(key, "L2_CPU") is True
    assert adapter._objects[key].offloaded is True
    assert adapter.restore_cache(key).offloaded is False
    adapter.shutdown()


def test_predictive_kv_prefetch_is_wired_into_inference_loop(system: CognitiveMMUSystem) -> None:
    from app.memory.predictive_paging import Prediction  # type: ignore

    kv = system.kv
    assert kv is not None
    page_id = system.manager.allocate_page(
        ("Predictive prefetch token validation alpha.\n" * 20), "predict.txt"
    ).pages[0].page_id
    fake = Prediction(
        prediction_id="PRD_TEST", session_id=system.session_id if hasattr(system, "session_id") else "",
        task_id="TASK_TEST", page_id=page_id, prediction_score=0.95, confidence=0.95,
        contributing_signals={"task": 0.95}, reason="test",
    )
    system.manager.prefetcher.predict_next_pages = lambda *args, **kwargs: [fake]  # type: ignore
    called = []
    original = kv.prefetch_caches

    async def recording(*args, **kwargs):
        called.append((args, kwargs))
        return await original(*args, **kwargs)

    kv.prefetch_caches = recording  # type: ignore
    model = MockModel(responses=["final answer"])
    result = asyncio.run(
        InferenceLoop(
            system.manager, model, system.settings, cache_runner=system.cache_runner
        ).run("Predictive prefetch task", prefetch=True)
    )
    assert result.success
    assert called, "inference loop should consult predictive KV prefetch"
