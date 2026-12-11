from __future__ import annotations

from dataclasses import replace

import pytest

from app.core.config import Settings
from app.distributed.controller import DistributedMemoryFabric
from app.distributed.demo import run_three_agent_demo
from app.distributed.models import MemoryExchange
from app.memory_lifecycle.store import LifecycleStore


@pytest.fixture
def fabric(tmp_path):
    settings = replace(Settings(), db_path=tmp_path / "dist.db")
    store = LifecycleStore(settings.db_path)
    instance = DistributedMemoryFabric(store, settings)
    instance.register_agent("agent_a", role="research")
    instance.register_agent("agent_b", role="architecture")
    instance.create_namespace("private_a", "agent_a", scope="private_agent")
    instance.create_namespace("team", "agent_a", scope="team_shared")
    try:
        yield instance, store
    finally:
        store.close()


def test_two_agent_sharing_and_unauthorized_rejection(fabric) -> None:
    f, _ = fabric
    memory_id = f.publish(
        "team", "agent_a", "verified finding", "jwt config",
        provenance={"source": "test"}, confidence=0.9,
    )["memory_id"]
    denied = f.exchange(
        "REQUEST_MEMORY", memory_id, "agent_b",
        destination_scope="team", requester_agent_id="agent_b",
    )
    assert denied["allowed"] is False
    assert f.exchange(
        "SHARE_MEMORY", memory_id, "agent_a",
        destination_scope="team", to_agent_id="agent_b",
    )["shared"] is True
    allowed = f.exchange(
        "REQUEST_MEMORY", memory_id, "agent_b",
        destination_scope="team", requester_agent_id="agent_b",
    )
    assert allowed["allowed"] is True
    assert allowed["memory"]["provenance"]["source"] == "test"


def test_private_namespace_isolation(fabric) -> None:
    f, _ = fabric
    private = f.publish(
        "private_a", "agent_a", "private hypothesis", "private hypothesis"
    )["memory_id"]
    assert f.search("private hypothesis", "agent_b") == []
    denied = f.exchange(
        "REQUEST_MEMORY", private, "agent_b",
        destination_scope="private_a", requester_agent_id="agent_b",
    )
    assert denied["allowed"] is False


def test_revocation_blocks_subsequent_access(fabric) -> None:
    f, _ = fabric
    memory_id = f.publish("team", "agent_a", "shared fact", "fact")["memory_id"]
    f.exchange("SHARE_MEMORY", memory_id, "agent_a", destination_scope="team", to_agent_id="agent_b")
    assert f.exchange(
        "REQUEST_MEMORY", memory_id, "agent_b",
        destination_scope="team", requester_agent_id="agent_b",
    )["allowed"]
    assert f.exchange("REVOKE_ACCESS", memory_id, "agent_b", to_agent_id="agent_b")["revoked"] == 1
    assert f.exchange(
        "REQUEST_MEMORY", memory_id, "agent_b",
        destination_scope="team", requester_agent_id="agent_b",
    )["allowed"] is False


def test_optimistic_concurrency_and_write_grant(fabric) -> None:
    f, _ = fabric
    memory_id = f.publish("team", "agent_a", "v1", "fact")["memory_id"]
    stale = f.exchange(
        "UPDATE_MEMORY", memory_id, "agent_a",
        content_reference="v2", version=99,
    )
    assert stale["updated"] is False
    f.governance.grant(memory_id, "agent_b", "write", "agent_a")
    good = f.exchange(
        "UPDATE_MEMORY", memory_id, "agent_b",
        content_reference="v2", version=1,
    )
    assert good["updated"] and good["memory"]["version"] == 2


def test_conflict_detection_preservation_and_resolution(fabric) -> None:
    f, _ = fabric
    a = f.registry.get_memory(f.publish("team", "agent_a", "uses jwt", "auth config")["memory_id"])
    b = f.registry.get_memory(f.publish("team", "agent_b", "does not use jwt", "auth config")["memory_id"])
    conflict = f.conflicts.record_conflict(a, b, "agent_b")
    assert conflict and conflict["category"] == "CONTRADICTORY_FACT"
    resolved = f.conflicts.resolve(conflict["conflict_id"], policy="preserve_both")
    assert resolved["preserved"] is True
    assert f.registry.get_memory(a.memory_id) is not None
    assert f.registry.get_memory(b.memory_id) is not None
    latest = f.conflicts.resolve(conflict["conflict_id"], policy="latest_verified")
    assert latest["resolved"] is True


def test_sync_retry_duplicate_and_recovery(fabric) -> None:
    f, _ = fabric
    memory_id = f.publish("team", "agent_a", "fact", "fact")["memory_id"]
    failed = f.sync.sync_memory(memory_id, "agent_b", fail=True)
    assert failed["status"] == "FAILED" and failed["attempts"] == 3
    recovered = f.sync.retry_pending(fail=False)
    assert recovered and recovered[0]["status"] == "COMPLETED"
    duplicate = f.sync.sync_memory(memory_id, "agent_b")
    assert duplicate["duplicate"] is True
    assert f.sync.statistics()["operations"] >= 2


def test_duplicate_events_are_idempotent(fabric) -> None:
    f, _ = fabric
    payload = {"memory_id": "DMEM_000001", "agent": "agent_a"}
    first = f.events.emit("MEMORY_SHARED", payload)
    second = f.events.emit("MEMORY_SHARED", payload)
    assert first["duplicate"] is False
    assert second["duplicate"] is True


def test_exchange_schema_validation() -> None:
    with pytest.raises(ValueError):
        MemoryExchange(operation="DELETE_EVERYTHING", memory_id="x", source_agent_id="a").validate()
    message = MemoryExchange(operation="PUBLISH_MEMORY", memory_id="", source_agent_id="a")
    with pytest.raises(ValueError):
        message.validate()


def test_three_agent_demonstration_running(tmp_path) -> None:
    settings = replace(Settings(), db_path=tmp_path / "demo.db")
    store = LifecycleStore(settings.db_path)
    try:
        result = run_three_agent_demo(settings, store)
    finally:
        store.close()
    assert result["private_denied"] is True
    assert result["authorized_read"] is True
    assert result["conflict_preserved"] is True
    assert result["revocation_effective"] is True
    assert any(s["action"] == "AGENT_B_UPDATES" and s["updated"] for s in result["steps"])
