"""Unified memory store with deterministic lexical retrieval and migrations."""
from __future__ import annotations

import hashlib
import re
from typing import Any

from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore
from .exceptions import NamespaceNotFound
from .models import UnifiedMemoryRecord

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*|\d+")


class UnifiedMemoryStore:
    def __init__(self, store: LifecycleStore) -> None:
        self.backend = store

    def store(self, record: UnifiedMemoryRecord) -> UnifiedMemoryRecord:
        data = record.to_row()
        if not data.get("integrity_metadata_json"):
            payload = f"{record.content_reference}|{record.semantic_descriptor}".encode()
            data["integrity_metadata_json"] = {
                "sha256": hashlib.sha256(payload).hexdigest(),
                "schema_version": record.schema_version,
            }
        self.backend.insert("unified_memories", **data)
        return self.get(record.memory_id) or record

    def get(self, memory_id: str) -> UnifiedMemoryRecord | None:
        row = self.backend.get("unified_memories", "memory_id", memory_id)
        return UnifiedMemoryRecord.from_row(row) if row else None

    def update(self, memory_id: str, **fields: Any) -> UnifiedMemoryRecord | None:
        current = self.get(memory_id)
        if current is None:
            return None
        allowed = {
            "content_reference", "semantic_descriptor", "confidence",
            "verification_status", "temporal_validity", "access_policy",
            "integrity_metadata", "namespace_id",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        updates["update_timestamp"] = utc_now()
        updates["version"] = current.version + 1
        for key in ("temporal_validity", "access_policy", "integrity_metadata"):
            if key in updates:
                updates[f"{key}_json"] = updates.pop(key)
        self.backend.update("unified_memories", "memory_id", memory_id, **updates)
        return self.get(memory_id)

    def touch(self, memory_id: str) -> None:
        self.backend.update(
            "unified_memories", "memory_id", memory_id,
            last_accessed_timestamp=utc_now(),
        )

    def retrieve(
        self, query: str, namespace_id: str | None = None, limit: int = 8
    ) -> list[UnifiedMemoryRecord]:
        where = {"namespace_id": namespace_id} if namespace_id else None
        rows = self.backend.rows("unified_memories", where, "update_timestamp DESC", 1000)
        terms = {t.lower() for t in _TOKEN_RE.findall(query)}
        scored = []
        for row in rows:
            if row["verification_status"] in {"QUARANTINED", "REJECTED"}:
                continue
            text = f"{row['semantic_descriptor']} {row['content_reference']}".lower()
            score = sum(1 for term in terms if term in text)
            if score:
                scored.append((score, row))
        scored.sort(key=lambda item: (-item[0], item[1]["memory_id"]))
        records = [UnifiedMemoryRecord.from_row(row) for _, row in scored[:limit]]
        # One transaction for all access updates instead of one commit per hit.
        self.touch_many([record.memory_id for record in records])
        return records

    def touch_many(self, memory_ids: list[str]) -> None:
        if not memory_ids:
            return
        stamp = utc_now()
        with self.backend._lock:
            self.backend._conn.executemany(
                "UPDATE unified_memories SET last_accessed_timestamp = ? WHERE memory_id = ?",
                [(stamp, memory_id) for memory_id in memory_ids],
            )
            self.backend._conn.commit()

    def list(self, namespace_id: str | None = None, limit: int = 200) -> list[UnifiedMemoryRecord]:
        where = {"namespace_id": namespace_id} if namespace_id else None
        return [
            UnifiedMemoryRecord.from_row(row)
            for row in self.backend.rows(
                "unified_memories", where, "update_timestamp DESC", limit
            )
        ]

    def delete(self, memory_id: str) -> bool:
        return self.backend.delete("unified_memories", "memory_id", memory_id)

    def ensure_namespace(self, namespace_id: str) -> None:
        if not namespace_id:
            raise NamespaceNotFound("namespace must not be empty")

    def migrate_from_v09(self) -> int:
        """Copy governed semantic facts into unified storage (idempotent)."""
        migrated = 0
        for fact in self.backend.rows("semantic_facts", limit=10000):
            memory_id = f"UNIFIED_{fact['fact_id']}"
            if self.get(memory_id):
                continue
            self.store(
                UnifiedMemoryRecord(
                    memory_id=memory_id,
                    namespace_id=fact.get("scope", "default"),
                    content_reference=fact.get("statement", ""),
                    semantic_descriptor=f"{fact.get('subject','')} {fact.get('predicate','')}",
                    memory_type="SEMANTIC_FACT",
                    source_id=", ".join(fact.get("supporting_document_ids", [])),
                    provenance={"migrated_from": "v0.4/semantic_facts", "fact_id": fact["fact_id"]},
                    confidence=0.5,
                    verification_status=(
                        "VERIFIED" if fact.get("evidence_status") == "SOURCE_VERIFIED"
                        else "UNVERIFIED"
                    ),
                )
            )
            migrated += 1
        return migrated
