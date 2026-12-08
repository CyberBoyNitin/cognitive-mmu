from __future__ import annotations

from dataclasses import replace

import pytest

from app.core.config import Settings
from app.cognitive.controller import CognitiveMemoryController
from app.memory_lifecycle.store import LifecycleStore


@pytest.fixture
def controller(tmp_path):
    settings = replace(
        Settings(), db_path=tmp_path / "cognitive.db",
        enable_multi_agent_memory=True,
    )
    store = LifecycleStore(settings.db_path)
    c = CognitiveMemoryController(store, settings)
    c.bind_session("SES_1", "TASK_1")
    try:
        yield c, store, settings
    finally:
        store.close()


def test_conflicting_facts_coexist_and_temporal_update(controller) -> None:
    c, _, _ = controller
    old = c.semantic.create_fact(
        "Project", "uses_python", "3.10", evidence_status="SOURCE_VERIFIED",
        supporting_document_ids=["DOC_1"], valid_from="2026-01-01", valid_until="2026-05-31",
    )
    new = c.semantic.create_fact(
        "Project", "uses_python", "3.12", evidence_status="SOURCE_VERIFIED",
        supporting_document_ids=["DOC_2"], valid_from="2026-06-01",
    )
    conflict = c.resolve_conflict(old.fact_id, new.fact_id, "supersede", "migration")
    assert conflict["category"] == "TEMPORAL_UPDATE"
    assert conflict["resolution"] == "SUPERSEDED_TEMPORALLY"
    facts = {f["fact_id"]: f for f in c.semantic.list_facts()}
    assert facts[old.fact_id]["lifecycle_state"] == "SUPERSEDED"
    assert facts[new.fact_id]["lifecycle_state"] == "CANDIDATE"
    assert c.conflict.get_conflict_history()


def test_scope_difference_is_preserved(controller) -> None:
    c, _, _ = controller
    a = c.semantic.create_fact("Project", "editor", "vim", scope="user_private")
    b = c.semantic.create_fact("Project", "editor", "emacs", scope="project_shared")
    conflict = c.resolve_conflict(a.fact_id, b.fact_id, "preserve", "different scopes")
    assert conflict["category"] == "SCOPE_DIFFERENCE"
    assert conflict["resolution"] == "PRESERVED_BOTH_SCOPES"


def test_forgetting_propagates_to_lineage_and_indexes(controller) -> None:
    c, store, _ = controller
    fact = c.semantic.create_fact("Project", "uses", "old-lib",
                                  supporting_document_ids=["DOC_1"])
    c.lineage.add_dependency(fact.fact_id, "FCT_DERIVED", "DERIVED_FROM")
    derived = c.semantic.create_fact("Derived", "based_on", fact.fact_id)
    c.lineage.add_dependency(fact.fact_id, derived.fact_id, "SUPPORTED_BY")
    assert c.lineage.get_dependents(fact.fact_id)
    c.forget_memory(fact.fact_id, "explicit deletion")
    states = {row["memory_id"]: row["lifecycle_state"] for row in store.rows("memory_states", limit=100)}
    assert states[fact.fact_id] == "DELETED"
    assert states[derived.fact_id] == "DELETED"
    assert c.retrieve_memory("old-lib") == []
    audit = store.rows("audit_events", limit=200)
    assert any(a["event_type"] == "MEMORY_FORGOTTEN" and "old-lib" not in str(a) for a in audit)


def test_snapshot_rollback_and_session_recovery(controller) -> None:
    c, _, _ = controller
    fact = c.semantic.create_fact("Project", "db", "PostgreSQL",
                                  supporting_document_ids=["DOC_1"])
    snapshot = c.snapshots.create_snapshot("before-delete")
    assert c.snapshots.verify_snapshot(snapshot["snapshot_id"])
    c.forget_memory(fact.fact_id, "test rollback")
    restored = c.snapshots.restore_snapshot(snapshot["snapshot_id"])
    assert restored
    state = c.store.get("memory_states", "memory_id", fact.fact_id)
    assert state["lifecycle_state"] != "DELETED"
    session = c.sessions.create_session("user1", "project1")
    c.bind_session(session["session_id"], "TASK_2")
    c.ingest_event("USER_MESSAGE", "restore me")
    assert c.sessions.restore_session_context(session["session_id"])["events"]


def test_multi_agent_ownership_and_permissions(controller) -> None:
    c, _, _ = controller
    c.agents.create_agent("agent_a", "owner_a", {"read": True, "write": True, "share": True})
    c.agents.create_agent("agent_b", "owner_b", {"read": True, "write": False})
    c.agents.assign_agent_scope("agent_a", "project_shared")
    assert c.agents.share_memory("FCT_000001", "agent_a", "agent_b", "project_shared")
    assert c.agents.revoke_memory_access("FCT_000001", "agent_b")
    assert c.agents.get_accessible_memories("agent_b") == []
    allowed, reason = c.governance.authorize(c.agents.get_agent("agent_b"), "write", "project_shared", "owner_a")
    assert not allowed and "cross-owner" in reason
