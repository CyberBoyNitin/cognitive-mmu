from __future__ import annotations

from dataclasses import replace

from app.core.config import Settings
from app.kv.cache_types import CompatibilityResult, CompatibilityVerdict, StorageTier
from app.kv.scheduling.cache_admission import CacheAdmissionController
from app.kv.scheduling.residency_policy import CacheResidencyPolicy
from app.memory.page import Page


def _page(address: str = "CMMU_KV_000001", **metadata):
    from app.kv.cache_handle import KVCacheAddress, KVCacheHandle

    return KVCacheHandle(
        cache_address=KVCacheAddress.parse(address),
        object_id="OBJ_000001", cache_key="KEY_1",
        token_fingerprint="tok", prefix_fingerprint="pfx",
        model_fingerprint="model", position_start=0, position_end=100,
        byte_size=1024, metadata=metadata,
    )


def test_residency_value_and_tier_selection() -> None:
    policy = CacheResidencyPolicy(Settings())
    value, components = policy.calculate_cache_value(
        _page(), {"expected_reuse": 1.0, "task_relevance": 1.0}
    )
    assert 0.0 <= value <= 1.0
    assert {"expected_reuse", "historical_reuse", "staleness"} <= set(components)
    decision = policy.select_cache_tier(_page(), {"expected_reuse": 1.0})
    assert decision.tier in {t.value for t in StorageTier}
    victim = policy.select_cache_eviction_candidate([_page("CMMU_KV_000001"), _page("CMMU_KV_000002")])
    assert victim is not None


def test_admission_modes_and_capacity() -> None:
    settings = replace(Settings(), kv_prefetch_mode="conservative")
    controller = CacheAdmissionController(settings)
    compatible = CompatibilityVerdict(CompatibilityResult.EXACT_MATCH, [])
    low = controller.evaluate(
        cache_address="CMMU_KV_000001", session_id="S1", tenant_id="default",
        compatibility=compatible, benefit=0.1, available_bytes=10000, required_bytes=100,
    )
    assert low.admitted is False and low.reason == "below_threshold"
    high = controller.evaluate(
        cache_address="CMMU_KV_000002", session_id="S1", tenant_id="default",
        compatibility=compatible, benefit=1.0, available_bytes=10000, required_bytes=100,
    )
    assert high.admitted
    no_capacity = controller.evaluate(
        cache_address="CMMU_KV_000003", session_id="S1", tenant_id="default",
        compatibility=compatible, benefit=1.0, available_bytes=10, required_bytes=100,
    )
    assert no_capacity.reason == "insufficient_capacity"


def test_disabled_mode_and_cross_session_rejection() -> None:
    disabled = CacheAdmissionController(replace(Settings(), kv_prefetch_mode="disabled"))
    verdict = CompatibilityVerdict(CompatibilityResult.EXACT_MATCH, [])
    decision = disabled.evaluate(
        cache_address="CMMU_KV_000001", session_id="S1", tenant_id="default",
        compatibility=verdict, benefit=1.0, available_bytes=10000, required_bytes=10,
    )
    assert decision.reason == "kv_prefetch_disabled"
    controller = CacheAdmissionController(Settings())
    cross = controller.evaluate(
        cache_address="CMMU_KV_000002", session_id="OTHER", tenant_id="default",
        compatibility=verdict, benefit=1.0, available_bytes=10000, required_bytes=10,
        context={"session_id": "S1"},
    )
    assert cross.reason == "cross_session_reuse_disabled"


def test_cooldown_blocks_speculative_admission() -> None:
    controller = CacheAdmissionController(Settings())
    controller.trigger_cooldown(30)
    verdict = CompatibilityVerdict(CompatibilityResult.EXACT_MATCH, [])
    decision = controller.evaluate(
        cache_address="CMMU_KV_000003", session_id="S1", tenant_id="default",
        compatibility=verdict, benefit=1.0, available_bytes=10000, required_bytes=10,
    )
    assert decision.reason == "prefetch_cooldown"
