from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from app.core.config import Settings
from app.core.tokenizer import Tokenizer
from app.inference.cache_aware_runner import CacheAwareRunner
from app.kv.cache_manager import KVCacheManager
from app.kv.cache_types import CacheState, StorageTier
from app.memory.page_store import PageStore


MESSAGES = [
    {"role": "system", "content": "You are a test assistant."},
    {"role": "user", "content": "Explain KV cache tiering."},
]


@pytest.fixture
def kv_env(tmp_path):
    settings = replace(
        Settings(),
        db_path=tmp_path / "kv.db",
        documents_dir=tmp_path / "documents",
        kv_nvme_path=tmp_path / "nvme",
        kv_nvme_offload_enabled=True,
    )
    store = PageStore(settings.db_path)
    kv = KVCacheManager(store, settings)
    runner = CacheAwareRunner(kv, Tokenizer(settings.tokenizer_backend, settings.tokenizer_model), settings)
    try:
        yield kv, runner, store
    finally:
        kv.shutdown()
        store.close()


def _register(kv, runner, session="S1", task="T1"):
    return asyncio.run(runner.prepare(MESSAGES, [], session, task))


def test_hierarchy_round_trip(kv_env) -> None:
    kv, runner, _ = kv_env
    execution = _register(kv, runner)
    address = execution.cache_address
    assert kv.storages[StorageTier.GPU].count() == 1
    offload_cpu = asyncio.run(kv.offload(address, "L2_CPU"))
    assert offload_cpu["status"] == "completed"
    assert kv.lifecycle.get_state(address) == CacheState.OFFLOADED
    assert kv.registry.get_cache_residency(address) == "L2_CPU"
    restore = asyncio.run(kv.restore(address, "L1_GPU"))
    assert restore["status"] == "completed"
    assert kv.lifecycle.get_state(address) == CacheState.ACTIVE
    assert kv.storages[StorageTier.GPU].count() == 1
    assert offload_cpu["byte_count"] == execution.byte_size
    assert kv.get_transfers(10)[0]["status"] == "completed"


def test_duplicate_transfer_suppression(kv_env) -> None:
    kv, runner, _ = kv_env
    address = _register(kv, runner).cache_address

    async def scenario():
        return await asyncio.gather(
            kv.offload(address, "L2_CPU"), kv.offload(address, "L2_CPU")
        )

    results = asyncio.run(scenario())
    assert all(r["status"] == "completed" for r in results)
    assert kv.get_events("KV_TRANSFER_DUPLICATE_SUPPRESSED")


def test_pins_and_references_block_destructive_transitions(kv_env) -> None:
    kv, runner, _ = kv_env
    address = _register(kv, runner).cache_address
    kv.lifecycle.pin(address)
    assert asyncio.run(kv.offload(address, "L2_CPU"))["status"] == "rejected"
    kv.lifecycle.unpin(address)
    kv.lifecycle.acquire_reference(address)
    assert kv.invalidate(address) is False
    kv.lifecycle.release_reference(address)
    assert kv.invalidate(address) is True
    assert kv.lifecycle.get_state(address) == CacheState.INVALID


def test_integrity_failure_rejects_restore_and_recomputes(kv_env) -> None:
    kv, runner, _ = kv_env
    address = _register(kv, runner).cache_address
    asyncio.run(kv.offload(address, "L2_CPU"))
    asyncio.run(kv.offload(address, "L3_NVME"))
    path = kv.storages[StorageTier.NVME]._path(address)
    data = bytearray(path.read_bytes())
    data[-5] ^= 0xFF
    path.write_bytes(bytes(data))
    restore = asyncio.run(kv.restore(address, "L2_CPU"))
    assert restore["status"] == "failed"
    assert kv.lifecycle.get_state(address) == CacheState.ERROR
    assert kv.registry.validate_cache_reference(address)[0] is False
    recomputed = _register(kv, runner, "S1", "T2")
    assert recomputed.status == "prefill_computed"


def test_cancelled_transfer_does_not_mark_destination(kv_env) -> None:
    kv, runner, _ = kv_env
    address = _register(kv, runner).cache_address
    kv.coordinator._cancelled.add("TRF_CANCEL_TEST")
    record = kv.transfer._do_transfer(
        address, StorageTier.GPU, StorageTier.CPU, "TRF_CANCEL_TEST"
    )
    assert record.status == "failed"
    assert "cancelled" in record.error
    assert kv.lifecycle.get_state(address) == CacheState.ACTIVE
    assert kv.storages[StorageTier.CPU].count() == 0
