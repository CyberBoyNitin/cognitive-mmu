"""Storage abstraction for governed memory records.

Wraps the existing SQLite PageStore so v0.1-v0.3 records stay intact. Generic
CRUD keeps future backends easy to add: implement the same small interface.
"""
from __future__ import annotations

import json
from typing import Any, Iterable

from ..memory.page_store import PageStore

_TABLES = {
    "memory_events", "episodes", "semantic_facts", "procedures",
    "consolidation_candidates", "conflicts", "memory_lineage", "memory_states",
    "snapshots", "sessions", "agents", "memory_access", "audit_events",
    "media_assets", "evidence_units", "cross_modal_relationships", "multimodal_events",
    "multimodal_embeddings",
    "telemetry_events", "policy_versions", "policy_stats", "memory_decisions", "experiments",
    "dist_agents", "dist_namespaces", "dist_memories", "dist_permissions",
    "dist_sync_operations", "dist_conflicts", "dist_events",
    "integrity_memories", "evidence_records", "verification_runs",
    "trust_transitions", "revalidation_schedule", "quarantine_records",
    "verification_events", "unified_memories",
}


class LifecycleStore(PageStore):
    """SQLite-backed lifecycle store with a narrow, swappable CRUD API."""

    def insert(self, table: str, **fields: Any) -> None:
        if table not in _TABLES:
            raise ValueError(f"Unsupported lifecycle table: {table}")
        columns = ", ".join(fields)
        placeholders = ", ".join("?" for _ in fields)
        values = [
            json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
            for value in fields.values()
        ]
        with self._lock:
            self._conn.execute(
                f"INSERT OR REPLACE INTO {table} ({columns}) VALUES ({placeholders})",
                values,
            )
            self._conn.commit()

    def rows(
        self,
        table: str,
        where: dict[str, Any] | None = None,
        order: str = "",
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        if table not in _TABLES:
            raise ValueError(f"Unsupported lifecycle table: {table}")
        query = f"SELECT * FROM {table}"
        params: list[Any] = []
        if where:
            clauses = [f"{key} = ?" for key in where]
            query += " WHERE " + " AND ".join(clauses)
            params.extend(where.values())
        if order:
            query += f" ORDER BY {order}"
        query += " LIMIT ?"
        params.append(limit)
        with self._lock:
            cursor = self._conn.execute(query, params)
            columns = [description[0] for description in cursor.description]
            data = [dict(zip(columns, row)) for row in cursor.fetchall()]
        for row in data:
            for key, value in list(row.items()):
                if isinstance(value, str) and key.endswith("_json"):
                    try:
                        row[key.removesuffix("_json")] = json.loads(value)
                    except json.JSONDecodeError:
                        row[key.removesuffix("_json")] = {}
        return data

    def get(self, table: str, key_field: str, key: str) -> dict[str, Any] | None:
        rows = self.rows(table, {key_field: key}, limit=1)
        return rows[0] if rows else None

    def update(self, table: str, key_field: str, key: str, **fields: Any) -> bool:
        if table not in _TABLES or not fields:
            return False
        assignments = ", ".join(f"{name} = ?" for name in fields)
        values = [
            json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
            for value in fields.values()
        ]
        with self._lock:
            cursor = self._conn.execute(
                f"UPDATE {table} SET {assignments} WHERE {key_field} = ?",
                [*values, key],
            )
            self._conn.commit()
            return cursor.rowcount > 0

    def delete(self, table: str, key_field: str, key: str) -> bool:
        if table not in _TABLES:
            return False
        with self._lock:
            cursor = self._conn.execute(
                f"DELETE FROM {table} WHERE {key_field} = ?", (key,)
            )
            self._conn.commit()
            return cursor.rowcount > 0

    def audit(self, event_type: str, payload: dict[str, Any], timestamp: str) -> None:
        self.insert(
            "audit_events", event_type=event_type, payload_json=payload, timestamp=timestamp
        )
