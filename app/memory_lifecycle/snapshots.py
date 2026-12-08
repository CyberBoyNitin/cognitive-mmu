"""Versioned memory-state snapshots and eligible rollback (v0.4)."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from .store import LifecycleStore

_TABLES = (
    "memory_events", "episodes", "semantic_facts", "procedures",
    "consolidation_candidates", "conflicts", "memory_lineage", "memory_states",
)


class MemorySnapshots:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()

    def create_snapshot(self, reason: str = "", policy_version: str = "v1") -> dict[str, Any]:
        if not self.settings.enable_memory_snapshots:
            raise RuntimeError("snapshots disabled")
        payload = {table: self.store.rows(table, limit=10000) for table in _TABLES}
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        snapshot_id = f"SNP_{self.store.next_sequence('snapshot'):06d}"
        record = {
            "snapshot_id": snapshot_id,
            "payload_json": payload,
            "checksum": hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
            "policy_version": policy_version,
            "created_at": utc_now(),
            "metadata_json": {"reason": reason},
        }
        self.store.insert("snapshots", **record)
        self.store.audit("MEMORY_SNAPSHOT_CREATED", {"snapshot_id": snapshot_id}, utc_now())
        return {k: v for k, v in record.items() if k != "payload_json"}

    def get_snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        row = self.store.get("snapshots", "snapshot_id", snapshot_id)
        if row and "payload" in row:
            row["payload_json"] = row["payload"]
        return row

    def verify_snapshot(self, snapshot_id: str) -> bool:
        row = self.get_snapshot(snapshot_id)
        if row is None:
            return False
        encoded = json.dumps(row["payload_json"], sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest() == row["checksum"]

    def compare_snapshots(self, first: str, second: str) -> dict[str, Any]:
        a = self.get_snapshot(first)
        b = self.get_snapshot(second)
        if a is None or b is None:
            raise ValueError("unknown snapshot")
        changes = {}
        for table in _TABLES:
            a_ids = {r.get(next(iter(r)), "") for r in a["payload_json"].get(table, [])}
            b_ids = {r.get(next(iter(r)), "") for r in b["payload_json"].get(table, [])}
            changes[table] = {"added": len(b_ids - a_ids), "removed": len(a_ids - b_ids)}
        return {"first": first, "second": second, "changes": changes}

    def restore_snapshot(self, snapshot_id: str, allow_deleted: bool = False) -> bool:
        if not self.settings.memory_rollback_enabled:
            return False
        row = self.get_snapshot(snapshot_id)
        if row is None or not self.verify_snapshot(snapshot_id):
            return False
        restored = 0
        for table, rows in row["payload_json"].items():
            if table not in _TABLES:
                continue
            for data in rows:
                if not allow_deleted and data.get("lifecycle_state") == "DELETED":
                    continue
                clean = {}
                for key, value in data.items():
                    if key.endswith("_json"):
                        if isinstance(value, str):
                            try:
                                value = json.loads(value)
                            except json.JSONDecodeError:
                                pass
                        clean[key] = value
                    elif f"{key}_json" in data:
                        # Skip the convenience-parsed duplicate produced by rows().
                        continue
                    else:
                        clean[key] = value
                self.store.insert(table, **clean)
                restored += 1
        self.store.audit(
            "MEMORY_ROLLBACK", {"snapshot_id": snapshot_id, "records_restored": restored},
            utc_now(),
        )
        return True

    def rollback_memory_change(self, snapshot_id: str) -> bool:
        return self.restore_snapshot(snapshot_id)
