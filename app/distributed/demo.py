"""Deterministic three-agent collaboration demonstration."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from ..core.config import Settings
from ..memory_lifecycle.store import LifecycleStore
from .controller import DistributedMemoryFabric


def run_three_agent_demo(settings: Settings, store: LifecycleStore) -> dict[str, Any]:
    fabric = DistributedMemoryFabric(store, settings)
    steps: list[dict[str, Any]] = []

    for agent, role in (("agent_a", "research"), ("agent_b", "architecture"), ("agent_c", "testing")):
        fabric.register_agent(agent, role=role)
        fabric.create_namespace(f"private_{agent}", agent, scope="private_agent")
    fabric.create_namespace("team_project", "agent_a", scope="team_shared")

    finding = fabric.publish(
        "team_project", "agent_a",
        "AUTH_FAILURE_CAUSE: missing JWT expiry configuration",
        "authentication failure jwt expiry config",
        provenance={"source": "research", "agent": "agent_a"}, confidence=0.9,
    )["memory_id"]
    steps.append({"step": 1, "action": "AGENT_A_PUBLISH", "memory_id": finding})

    private = fabric.publish(
        "private_agent_a", "agent_a", "private research hypothesis",
        "private hypothesis", provenance={"agent": "agent_a"},
    )["memory_id"]
    denied = fabric.exchange(
        "REQUEST_MEMORY", private, "agent_b",
        destination_scope="private_agent_a", requester_agent_id="agent_b",
    )
    steps.append({"step": 2, "action": "PRIVATE_ACCESS_DENIED", "allowed": denied["allowed"]})

    for permission in ("read", "write", "share"):
        fabric.governance.grant(finding, "agent_b", permission, "agent_a")
    authorized = fabric.exchange(
        "REQUEST_MEMORY", finding, "agent_b",
        destination_scope="team_project", requester_agent_id="agent_b",
    )
    steps.append({"step": 3, "action": "AGENT_B_RETRIEVES", "allowed": authorized["allowed"]})

    fabric.exchange(
        "SHARE_MEMORY", finding, "agent_b",
        destination_scope="team_project", to_agent_id="agent_c",
    )
    update = fabric.exchange(
        "UPDATE_MEMORY", finding, "agent_b",
        content_reference="AUTH_FAILURE_FIXED: JWT expiry config restored",
        semantic_descriptor="authentication failure jwt expiry config fixed",
        version=1, confidence=0.85,
    )
    steps.append({
        "step": 4, "action": "AGENT_B_UPDATES", "updated": update["updated"],
        "version": update["memory"]["version"] if update["memory"] else None,
    })

    context = fabric.search("authentication failure jwt expiry", "agent_c")
    steps.append({"step": 5, "action": "AGENT_C_CONTEXT", "results": [r["memory_id"] for r in context]})

    stale = fabric.publish(
        "team_project", "agent_a",
        "AUTH_FAILURE_CAUSE: JWT expiry is not required",
        "authentication failure jwt expiry config",
        provenance={"agent": "agent_a", "stale": True}, confidence=0.6,
        memory_id=f"DMEM_STALE_{finding[-3:]}",
    )["memory_id"]
    conflict = fabric.conflicts.record_conflict(
        fabric.registry.get_memory(finding), fabric.registry.get_memory(stale), "agent_c"
    )
    resolution = fabric.conflicts.resolve(
        conflict["conflict_id"], policy="evidence_strength"
    ) if conflict else {"resolved": False}
    revoked = fabric.exchange(
        "REVOKE_ACCESS", finding, "agent_c", to_agent_id="agent_c"
    )
    after_revoke = fabric.exchange(
        "REQUEST_MEMORY", finding, "agent_c",
        destination_scope="team_project", requester_agent_id="agent_c",
    )
    steps.extend(
        [
            {"step": 6, "action": "CONFLICT_DETECTED", "category": conflict["category"] if conflict else None},
            {"step": 7, "action": "CONFLICT_RESOLVED", "resolution": resolution["resolution"]},
            {"step": 8, "action": "ACCESS_REVOKED", "removed": revoked["revoked"],
             "subsequent_allowed": after_revoke["allowed"]},
        ]
    )
    sync = fabric.sync.sync_memory(finding, "agent_c")
    steps.append({"step": 9, "action": "SYNC", "status": sync["status"]})
    return {
        "scenario": "three_agent_collaboration", "steps": steps,
        "private_denied": denied["allowed"] is False,
        "authorized_read": authorized["allowed"] is True,
        "conflict_preserved": conflict is not None,
        "revocation_effective": after_revoke["allowed"] is False,
        "status": fabric.status(),
    }
