from __future__ import annotations

from dataclasses import replace

import pytest

from app.core.config import Settings
from app.integrity.controller import MemoryIntegrityController
from app.memory_lifecycle.store import LifecycleStore


@pytest.fixture
def ic(tmp_path):
    settings = replace(Settings(), db_path=tmp_path / "integrity.db")
    store = LifecycleStore(settings.db_path)
    controller = MemoryIntegrityController(store, settings)
    controller.bind("SESSION_1", "TASK_1")
    try:
        yield controller, store
    finally:
        store.close()


def _seed(controller, memory_id="M1", content="JWT expiry configured", source="DOC_1"):
    controller.register_memory(
        memory_id, content, source_id=source,
        provenance={"source": "test"}, confidence=0.8,
    )
    controller.add_evidence(memory_id, f"E_{memory_id}", content, source_id=source,
                            trust_level="SOURCE_VERIFIED")


def test_correct_memory_becomes_verified(ic) -> None:
    controller, _ = ic
    _seed(controller)
    result = controller.verify("M1")
    assert result["status"] == "VERIFIED"
    assert result["score"] >= 0.8
    assert result["evidence_coverage"] == 1.0
    assert controller.trust.current("M1") == "VERIFIED"
    assert controller.explain("M1").startswith("M1:")


def test_missing_evidence_is_unverified_not_invented(ic) -> None:
    controller, _ = ic
    controller.register_memory("M2", "unsupported claim", source_id="DOC_X")
    result = controller.verify("M2")
    assert result["status"] == "UNVERIFIED"
    assert result["evidence_coverage"] == 0.0
    assert "insufficient evidence" in " ".join(result["reasons"])


def test_invalid_source_reference(ic) -> None:
    controller, _ = ic
    _seed(controller)
    controller.add_evidence("M1", "E_BAD", "other content", source_id="DOC_OTHER")
    result = controller.verify("M1")
    assert result["strategy_results"]["exact_source"] == 0.0
    assert result["status"] in {"PARTIALLY_VERIFIED", "UNVERIFIED"}


def test_evidence_updated_after_memory_creation(ic) -> None:
    controller, store = ic
    _seed(controller)
    controller.verify("M1")
    controller.add_evidence("M1", "E_NEW", "JWT expiry configured and enforced",
                            source_id="DOC_1", trust_level="HUMAN_APPROVED")
    after = controller.verify("M1", verified_by="agent_b")
    assert after["status"] == "VERIFIED"
    assert after["verified_by"] == "agent_b"
    assert len(controller.inspector.inspect("M1")["verification_runs"]) >= 3


def test_temporal_expiry_and_mark_outdated(ic) -> None:
    controller, store = ic
    controller.register_memory(
        "M_OLD", "old API version", source_id="DOC_OLD",
        temporal_validity={"valid_until": "2020-01-01T00:00:00+00:00"},
    )
    controller.add_evidence("M_OLD", "E_OLD", "old API version", source_id="DOC_OLD")
    controller.verify("M_OLD")
    row = store.get("integrity_memories", "memory_id", "M_OLD")
    assert controller.temporal.is_expired(row) is True
    controller.trust.transition("M_OLD", "OUTDATED", "expired")
    assert controller.trust.current("M_OLD") == "OUTDATED"
    assert len(controller.trust.history("M_OLD")) >= 1


def test_drift_detection_preserves_original(ic) -> None:
    controller, store = ic
    _seed(controller, "M_DRIFT", "API version 2 active", "DOC_2")
    controller.verify("M_DRIFT")
    report = controller.detect_drift("M_DRIFT", "API version 1 active", "DOC_OLD")
    assert report["detected"] is True
    assert report["category"] == "VERSION_MISMATCH"
    assert controller.trust.current("M_DRIFT") == "CONFLICTED"
    assert store.get("integrity_memories", "memory_id", "M_DRIFT")["content_preview"] == "API version 2 active"


def test_quarantine_and_restore(ic) -> None:
    controller, _ = ic
    _seed(controller)
    controller.verify("M1")
    assert controller.quarantine("M1", "evidence invalid") is True
    assert controller.trust.current("M1") == "QUARANTINED"
    assert controller.retrieve("JWT", "strict") == []
    assert controller.restore("M1", "VERIFIED") is True
    assert controller.trust.current("M1") == "VERIFIED"
    assert controller.reject("M1", "operator decision") is False
    assert controller.trust.current("M1") == "VERIFIED"


def test_trust_aware_retrieval_policies(ic) -> None:
    controller, _ = ic
    _seed(controller, "M_VERIFIED")
    controller.verify("M_VERIFIED")
    controller.register_memory("M_UNVERIFIED", "maybe true")
    strict = controller.retrieve("JWT", "strict")
    exploratory = controller.retrieve("JWT", "exploratory")
    assert any(r["memory_id"] == "M_VERIFIED" for r in strict)
    assert all(r["verification_status"] == "VERIFIED" for r in strict)
    assert any(r["memory_id"] == "M_UNVERIFIED" for r in exploratory)


def test_unauthorized_verification_change_denied(ic) -> None:
    controller, _ = ic
    _seed(controller)
    controller.verify("M1")
    assert controller.quarantine_manager.restore(
        "M1", "VERIFIED", actor="attacker", authorized=False
    ) is False
    events = controller.telemetry.list("TRUST_POLICY_APPLIED")
    assert events


def test_revalidation_scheduler(ic) -> None:
    controller, store = ic
    _seed(controller)
    scheduled = controller.schedule_revalidation("M1", "scheduled maintenance")
    assert scheduled and scheduled["status"] == "PENDING"
    assert controller.scheduler.statistics()["scheduled"] == 1
    store.update(
        "revalidation_schedule", "memory_id", "M1",
        due_at="2020-01-01T00:00:00+00:00",
    )
    results = controller.process_due()
    assert results and results[0]["memory_id"] == "M1"


def test_distributed_verification_preserves_provenance(ic) -> None:
    controller, _ = ic
    _seed(controller)
    result = controller.verify("M1", verified_by="agent_b")
    assert result["verified_by"] == "agent_b"
    report = controller.inspector.inspect("M1")
    assert report["verification_runs"][-1]["verified_by"] == "agent_b"
    assert report["memory"]["provenance"]["source"] == "test"
