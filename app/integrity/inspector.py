"""Explainable verification inspector."""
from __future__ import annotations

from typing import Any

from ..memory_lifecycle.store import LifecycleStore
from .temporal import TemporalValidityEngine


class IntegrityInspector:
    def __init__(self, store: LifecycleStore) -> None:
        self.store = store
        self.temporal = TemporalValidityEngine()

    def inspect(self, memory_id: str) -> dict[str, Any]:
        memory = self.store.get("integrity_memories", "memory_id", memory_id)
        if memory is None:
            return {}
        evidence = self.store.rows("evidence_records", {"memory_id": memory_id}, limit=500)
        runs = self.store.rows("verification_runs", {"memory_id": memory_id}, limit=500)
        transitions = self.store.rows("trust_transitions", {"memory_id": memory_id}, limit=500)
        quarantine = self.store.get("quarantine_records", "memory_id", memory_id)
        schedule = self.store.get("revalidation_schedule", "memory_id", memory_id)
        last = next((r for r in runs if r["strategy"] == "combined"), None)
        temporal = self.temporal.classify(memory)
        return {
            "memory": memory,
            "evidence": evidence,
            "verification_runs": runs,
            "trust_history": transitions,
            "quarantine": quarantine,
            "revalidation": schedule,
            "temporal": temporal,
            "explanation": (
                f"{memory_id}: status={memory['verification_status']}, "
                f"integrity={round(memory['integrity_score'], 3)}, "
                f"confidence={memory['confidence']}, "
                f"evidence={len(evidence)}, runs={len(runs)}, "
                f"last_result={last['result'] if last else 'none'}, "
                f"temporal={temporal['category']} "
                f"({'expired' if temporal['expired'] else 'active'}), "
                f"transitions={len(transitions)}"
            ),
        }

    def retrieval_reason(self, memory_id: str, policy: str) -> str:
        report = self.inspect(memory_id)
        if not report:
            return f"{memory_id}: unknown memory; excluded"
        memory = report["memory"]
        if memory["verification_status"] in {"QUARANTINED", "REJECTED"}:
            return f"{memory_id}: excluded (quarantined/rejected)"
        return (
            f"{memory_id}: included under {policy}; "
            f"status={memory['verification_status']}, "
            f"score={round(memory['integrity_score'], 3)}"
        )
