"""Validated procedural memory (skills) with versioning and audit."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from .store import LifecycleStore


@dataclass
class Procedure:
    procedure_id: str
    name: str
    purpose: str
    context: list[str]
    preconditions: list[str]
    permissions: list[str]
    steps: list[str]
    expected_result: str
    failure_modes: list[str]
    supporting_episodes: list[str]
    validations: list[dict[str, Any]]
    version: int
    last_success: str
    success_count: int
    failure_count: int
    lifecycle_state: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


class ProceduralMemory:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()

    def create_procedure(
        self,
        name: str,
        steps: list[str],
        purpose: str = "",
        context: list[str] | None = None,
        preconditions: list[str] | None = None,
        permissions: list[str] | None = None,
        expected_result: str = "",
        failure_modes: list[str] | None = None,
        supporting_episodes: list[str] | None = None,
    ) -> Procedure:
        if not self.settings.enable_procedural_memory:
            raise RuntimeError("procedural memory disabled")
        procedure = Procedure(
            procedure_id=f"PRC_{self.store.next_sequence('procedure'):06d}",
            name=name, purpose=purpose, context=list(context or []),
            preconditions=list(preconditions or []), permissions=list(permissions or []),
            steps=list(steps), expected_result=expected_result,
            failure_modes=list(failure_modes or []),
            supporting_episodes=list(supporting_episodes or []),
            validations=[], version=1, last_success="",
            success_count=0, failure_count=0,
            lifecycle_state="CANDIDATE", created_at=utc_now(),
        )
        self._save(procedure)
        self.store.audit(
            "PROCEDURE_CREATED",
            {"procedure_id": procedure.procedure_id, "name": name, "state": "CANDIDATE"},
            utc_now(),
        )
        return procedure

    def _save(self, procedure: Procedure) -> None:
        self.store.insert(
            "procedures",
            procedure_id=procedure.procedure_id, name=procedure.name,
            purpose=procedure.purpose, context_json=procedure.context,
            preconditions_json=procedure.preconditions,
            permissions_json=procedure.permissions, steps_json=procedure.steps,
            expected_result=procedure.expected_result,
            failure_modes_json=procedure.failure_modes,
            supporting_episodes_json=procedure.supporting_episodes,
            validations_json=procedure.validations, version=procedure.version,
            last_success=procedure.last_success,
            success_count=procedure.success_count,
            failure_count=procedure.failure_count,
            lifecycle_state=procedure.lifecycle_state,
            created_at=procedure.created_at, metadata_json={},
        )
        self.store.insert(
            "memory_states", memory_id=procedure.procedure_id,
            memory_type="PROCEDURE", lifecycle_state=procedure.lifecycle_state,
            scope="project_shared", version=procedure.version, updated_at=utc_now(),
        )

    def get_procedure(self, procedure_id: str) -> dict[str, Any] | None:
        return self.store.get("procedures", "procedure_id", procedure_id)

    def list_procedures(self, lifecycle_state: str | None = None) -> list[dict[str, Any]]:
        return self.store.rows(
            "procedures", {"lifecycle_state": lifecycle_state} if lifecycle_state else None,
            "created_at DESC", 100,
        )

    def validate_procedure(
        self, procedure_id: str, evidence: str, valid: bool = True
    ) -> bool:
        row = self.get_procedure(procedure_id)
        if row is None:
            return False
        validations = list(row.get("validations", []))
        validations.append({"evidence": evidence, "valid": valid, "at": utc_now()})
        positive = sum(1 for v in validations if v["valid"])
        state = "VALIDATED" if positive >= 2 and len(validations) >= 2 else row["lifecycle_state"]
        updated = self.store.update(
            "procedures", "procedure_id", procedure_id,
            validations_json=validations, lifecycle_state=state,
        )
        if updated and state == "VALIDATED":
            self.store.audit(
                "PROCEDURE_VALIDATED",
                {"procedure_id": procedure_id, "validations": positive},
                utc_now(),
            )
        return updated

    def execute_procedure_reference(
        self, procedure_id: str, authorized: bool = True
    ) -> dict[str, Any] | None:
        row = self.get_procedure(procedure_id)
        if row is None or row["lifecycle_state"] != "VALIDATED" or not authorized:
            return None
        self.store.audit(
            "PROCEDURE_EXECUTED", {"procedure_id": procedure_id, "version": row["version"]},
            utc_now(),
        )
        return {
            "procedure_id": procedure_id,
            "name": row["name"],
            "steps": list(row["steps"]),
            "preconditions": row["preconditions"],
            "note": "reference only; this system does not execute arbitrary actions",
        }

    def record_outcome(self, procedure_id: str, success: bool, failure: str = "") -> bool:
        row = self.get_procedure(procedure_id)
        if row is None:
            return False
        success_count = int(row.get("success_count", 0)) + int(success)
        failure_count = int(row.get("failure_count", 0)) + int(not success)
        failures = list(row.get("failure_modes", []))
        if failure and failure not in failures:
            failures.append(failure)
        updates = {
            "success_count": success_count, "failure_count": failure_count,
            "failure_modes_json": failures,
        }
        if success:
            updates["last_success"] = utc_now()
        elif failure_count >= 3 and success_count == 0:
            updates["lifecycle_state"] = "DORMANT"
            self.store.audit(
                "PROCEDURE_FAILED", {"procedure_id": procedure_id, "failures": failure_count},
                utc_now(),
            )
        return self.store.update("procedures", "procedure_id", procedure_id, **updates)

    def update_version(self, procedure_id: str, steps: list[str], reason: str) -> bool:
        row = self.get_procedure(procedure_id)
        if row is None:
            return False
        validations = list(row.get("validations", []))
        validations.append({"evidence": reason, "valid": True, "at": utc_now(), "version_bump": True})
        return self.store.update(
            "procedures", "procedure_id", procedure_id,
            steps_json=steps, version=int(row["version"]) + 1,
            lifecycle_state="CANDIDATE", validations_json=validations,
        )

    def deprecate(self, procedure_id: str, reason: str) -> bool:
        updated = self.store.update(
            "procedures", "procedure_id", procedure_id, lifecycle_state="DEPRECATED"
        )
        if updated:
            self.store.audit(
                "PROCEDURE_DEPRECATED", {"procedure_id": procedure_id, "reason": reason},
                utc_now(),
            )
        return updated
