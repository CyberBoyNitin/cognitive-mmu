"""Memory Integrity Controller — v0.9 central coordinator."""
from __future__ import annotations

import hashlib
from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore
from .drift import DriftDetector
from .evidence_verifier import EvidenceVerifier
from .inspector import IntegrityInspector
from .models import IntegrityMemory
from .quarantine import QuarantineManager
from .revalidation import RevalidationScheduler
from .retrieval import TrustAwareRetrieval
from .telemetry import VerificationTelemetry
from .temporal import TemporalValidityEngine
from .trust import TrustClassifier


class MemoryIntegrityController:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.telemetry = VerificationTelemetry(store, self.settings)
        self.temporal = TemporalValidityEngine(self.settings)
        self.trust = TrustClassifier(store, self.settings, self.telemetry)
        self.verifier = EvidenceVerifier(store, self.settings, self.telemetry)
        self.drift = DriftDetector(self.settings)
        self.scheduler = RevalidationScheduler(store, self.settings, self.temporal)
        self.retrieval = TrustAwareRetrieval(self.settings)
        self.quarantine_manager = QuarantineManager(
            store, self.settings, self.telemetry, self.trust
        )
        self.inspector = IntegrityInspector(store)
        self.session_id = ""
        self.task_id = ""

    def bind(self, session_id: str, task_id: str = "") -> None:
        self.session_id = session_id
        self.task_id = task_id

    def register_memory(
        self,
        memory_id: str,
        content_preview: str,
        source_id: str = "",
        source_agent_id: str = "",
        confidence: float = 0.0,
        evidence_refs: list[str] | None = None,
        temporal_validity: dict[str, Any] | None = None,
        provenance: dict[str, Any] | None = None,
        namespace_id: str = "",
        **metadata: Any,
    ) -> IntegrityMemory:
        memory = IntegrityMemory(
            memory_id=memory_id, content_preview=content_preview,
            source_id=source_id, source_agent_id=source_agent_id,
            confidence=confidence, evidence_refs=list(evidence_refs or []),
            temporal_validity=temporal_validity or {},
            provenance=provenance or {}, namespace_id=namespace_id,
            metadata=metadata,
        )
        data = memory.to_dict()
        data["evidence_refs_json"] = data.pop("evidence_refs")
        data["temporal_validity_json"] = data.pop("temporal_validity")
        data["provenance_json"] = data.pop("provenance")
        data["metadata_json"] = data.pop("metadata")
        self.store.insert("integrity_memories", **data)
        return memory

    def add_evidence(
        self,
        memory_id: str,
        evidence_id: str,
        content_preview: str,
        source_id: str = "",
        trust_level: str = "SOURCE_UNVERIFIED",
        valid_until: str = "",
        evidence_type: str = "DOCUMENT",
    ) -> dict[str, Any]:
        record = {
            "evidence_id": evidence_id, "memory_id": memory_id,
            "source_id": source_id, "evidence_type": evidence_type,
            "content_preview": content_preview,
            "integrity_hash": hashlib.sha256(content_preview.encode()).hexdigest(),
            "valid_from": utc_now(), "valid_until": valid_until,
            "trust_level": trust_level, "created_at": utc_now(),
            "metadata_json": {},
        }
        self.store.insert("evidence_records", **record)
        memory = self.store.get("integrity_memories", "memory_id", memory_id)
        if memory:
            refs = list(memory.get("evidence_refs", []))
            if evidence_id not in refs:
                refs.append(evidence_id)
                self.store.update(
                    "integrity_memories", "memory_id", memory_id,
                    evidence_refs_json=refs,
                )
        return record

    def verify(self, memory_id: str, verified_by: str = "system") -> dict[str, Any]:
        memory_row = self.store.get("integrity_memories", "memory_id", memory_id)
        if memory_row is None:
            return {"error": "unknown memory"}
        memory = IntegrityMemory(
            memory_id=memory_row["memory_id"],
            source_id=memory_row["source_id"],
            source_agent_id=memory_row["source_agent_id"],
            content_preview=memory_row["content_preview"],
            creation_timestamp=memory_row["creation_timestamp"],
            last_verified_timestamp=memory_row["last_verified_timestamp"],
            evidence_refs=memory_row.get("evidence_refs", []),
            confidence=memory_row["confidence"],
            verification_status=memory_row["verification_status"],
            temporal_validity=memory_row.get("temporal_validity", {}),
            provenance=memory_row.get("provenance", {}),
            version=memory_row["version"],
            integrity_score=memory_row["integrity_score"],
            namespace_id=memory_row["namespace_id"],
        )
        result = self.verifier.verify(memory, verified_by)
        target = result.status
        if target == "UNVERIFIED" and memory.verification_status in {"VERIFIED", "PARTIALLY_VERIFIED"}:
            target = "PARTIALLY_VERIFIED"
        self.trust.transition(
            memory_id, target,
            f"verification score={result.score:.3f}; strategies={result.strategy_results}",
            verified_by,
        )
        self.scheduler.mark_done(memory_id)
        return result.to_dict()

    def detect_drift(self, memory_id: str, new_claim: str, source_id: str = "") -> dict[str, Any]:
        row = self.store.get("integrity_memories", "memory_id", memory_id)
        if row is None:
            return {"detected": False, "reason": "unknown memory"}
        report = self.drift.detect(row, new_claim, source_id)
        if report.detected:
            self.telemetry.emit(
                "MEMORY_CONTRADICTION_FOUND",
                {"memory_id": memory_id, "category": report.category},
            )
            self.trust.transition(
                memory_id, "CONFLICTED", f"drift: {report.category}", "system"
            )
        return report.to_dict()

    def retrieve(
        self, query: str, policy: str | None = None
    ) -> list[dict[str, Any]]:
        rows = self.store.rows("integrity_memories", limit=5000)
        results = self.retrieval.filter(rows, policy, query)
        for result in results:
            if self.temporal.is_expired(
                self.store.get("integrity_memories", "memory_id", result["memory_id"])
            ):
                result["verification_status"] = "OUTDATED"
                result["reason"] += "; temporal validity expired"
        return results

    def schedule_revalidation(self, memory_id: str, reason: str = "manual") -> dict[str, Any] | None:
        row = self.store.get("integrity_memories", "memory_id", memory_id)
        return self.scheduler.schedule(row, reason) if row else None

    def process_due(self, verified_by: str = "scheduler") -> list[dict[str, Any]]:
        results = []
        for item in self.scheduler.due():
            results.append(self.verify(item["memory_id"], verified_by))
        return results

    def quarantine(
        self, memory_id: str, reason: str, evidence: dict[str, Any] | None = None,
        actor: str = "system",
    ) -> bool:
        return self.quarantine_manager.quarantine(memory_id, reason, evidence, actor)

    def restore(self, memory_id: str, state: str = "VERIFIED", actor: str = "system") -> bool:
        return self.quarantine_manager.restore(memory_id, state, actor)

    def reject(self, memory_id: str, reason: str, actor: str = "system") -> bool:
        return self.quarantine_manager.reject(memory_id, reason, actor)

    def explain(self, memory_id: str) -> str:
        return self.inspector.inspect(memory_id).get("explanation", f"Unknown: {memory_id}")

    def status(self) -> dict[str, Any]:
        memories = self.store.rows("integrity_memories", limit=10000)
        by_status: dict[str, int] = {}
        for memory in memories:
            state = memory["verification_status"]
            by_status[state] = by_status.get(state, 0) + 1
        return {
            "enabled": self.settings.enable_memory_verification,
            "memories": len(memories),
            "by_trust_state": by_status,
            "evidence_records": len(self.store.rows("evidence_records", limit=10000)),
            "verification_runs": len(self.store.rows("verification_runs", limit=10000)),
            "telemetry": self.telemetry.stats(),
            "revalidation": self.scheduler.statistics(),
            "quarantined": len(self.quarantine_manager.list_quarantined()),
            "trust_policy": self.settings.trust_retrieval_policy,
        }

    def format_status(self) -> str:
        state = self.status()
        return "\n".join(
            [
                "COGNITIVE MMU v0.9 — MEMORY INTEGRITY",
                f"  Memories: {state['memories']}",
                f"  Evidence records: {state['evidence_records']}",
                f"  Verification runs: {state['verification_runs']}",
                f"  Quarantined: {state['quarantined']}",
                f"  Trust policy: {state['trust_policy']}",
            ]
            + [f"  {k}: {v}" for k, v in sorted(state["by_trust_state"].items())]
        )
