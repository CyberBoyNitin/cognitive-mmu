"""Fact-level semantic memory with provenance, versions and temporal validity."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from .store import LifecycleStore


@dataclass
class MemoryFact:
    fact_id: str
    subject: str
    predicate: str
    object: str
    statement: str
    supporting_event_ids: list[str]
    supporting_document_ids: list[str]
    evidence_status: str
    source_type: str
    confidence_metadata: dict[str, Any]
    valid_from: str
    valid_until: str
    observed_at: str
    recorded_at: str
    scope: str
    privacy_class: str
    version: int = 1
    lifecycle_state: str = "CANDIDATE"
    superseded_by: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__}


class SemanticMemoryV2:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()

    def create_fact(
        self,
        subject: str,
        predicate: str,
        obj: str,
        statement: str | None = None,
        supporting_event_ids: list[str] | None = None,
        supporting_document_ids: list[str] | None = None,
        evidence_status: str = "SOURCE_UNVERIFIED",
        source_type: str = "MODEL_INFERRED",
        confidence_metadata: dict[str, Any] | None = None,
        valid_from: str = "",
        valid_until: str = "",
        observed_at: str = "",
        scope: str | None = None,
        privacy_class: str = "internal",
        lifecycle_state: str = "CANDIDATE",
    ) -> MemoryFact:
        if not self.settings.enable_semantic_memory:
            raise RuntimeError("semantic memory disabled")
        fact = MemoryFact(
            fact_id=f"FCT_{self.store.next_sequence('semantic_fact'):06d}",
            subject=subject, predicate=predicate, object=obj,
            statement=statement or f"{subject} {predicate} {obj}",
            supporting_event_ids=list(supporting_event_ids or []),
            supporting_document_ids=list(supporting_document_ids or []),
            evidence_status=evidence_status, source_type=source_type,
            confidence_metadata=confidence_metadata or {},
            valid_from=valid_from, valid_until=valid_until,
            observed_at=observed_at or utc_now(), recorded_at=utc_now(),
            scope=scope or self.settings.memory_default_scope,
            privacy_class=privacy_class, lifecycle_state=lifecycle_state,
        )
        self._save(fact)
        self.store.audit(
            "FACT_CREATED",
            {"fact_id": fact.fact_id, "subject": subject, "source_type": source_type},
            utc_now(),
        )
        return fact

    def _save(self, fact: MemoryFact) -> None:
        self.store.insert(
            "semantic_facts",
            fact_id=fact.fact_id, subject=fact.subject, predicate=fact.predicate,
            object=fact.object, statement=fact.statement,
            supporting_event_ids_json=fact.supporting_event_ids,
            supporting_document_ids_json=fact.supporting_document_ids,
            evidence_status=fact.evidence_status, source_type=fact.source_type,
            confidence_json=fact.confidence_metadata,
            valid_from=fact.valid_from, valid_until=fact.valid_until,
            observed_at=fact.observed_at, recorded_at=fact.recorded_at,
            scope=fact.scope, privacy_class=fact.privacy_class,
            version=fact.version, lifecycle_state=fact.lifecycle_state,
            superseded_by=fact.superseded_by,
        )
        self.store.insert(
            "memory_states", memory_id=fact.fact_id, memory_type="SEMANTIC_FACT",
            lifecycle_state=fact.lifecycle_state, scope=fact.scope, version=fact.version,
            updated_at=utc_now(),
        )

    def get_fact(self, fact_id: str) -> dict[str, Any] | None:
        return self.store.get("semantic_facts", "fact_id", fact_id)

    def list_facts(self, **filters: Any) -> list[dict[str, Any]]:
        allowed = {
            "subject", "predicate", "object", "evidence_status", "source_type",
            "scope", "lifecycle_state", "superseded_by",
        }
        return self.store.rows(
            "semantic_facts", {k: v for k, v in filters.items() if k in allowed},
            "recorded_at DESC", 200,
        )

    def update_fact(self, fact_id: str, **fields: Any) -> bool:
        row = self.get_fact(fact_id)
        if row is None:
            return False
        allowed = {
            "statement", "object", "evidence_status", "valid_from", "valid_until",
            "lifecycle_state", "privacy_class", "superseded_by",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        updates["version"] = int(row.get("version", 1)) + 1
        updated = self.store.update("semantic_facts", "fact_id", fact_id, **updates)
        if updated:
            self.store.audit("FACT_UPDATED", {"fact_id": fact_id, "version": updates["version"]}, utc_now())
        return updated

    def supersede_fact(self, old_id: str, new_id: str, reason: str = "") -> bool:
        old = self.get_fact(old_id)
        new = self.get_fact(new_id)
        if old is None or new is None:
            return False
        updated = self.update_fact(old_id, superseded_by=new_id, lifecycle_state="SUPERSEDED")
        if updated:
            self.store.audit(
                "FACT_SUPERSEDED",
                {"old_fact_id": old_id, "new_fact_id": new_id, "reason": reason},
                utc_now(),
            )
        return updated
