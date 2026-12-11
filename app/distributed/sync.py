"""Version-based, idempotent synchronization with retry handling."""
from __future__ import annotations

from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore
from .registry import DistributedMemoryRegistry


class SyncManager:
    def __init__(
        self, registry: DistributedMemoryRegistry, settings: Settings | None = None
    ) -> None:
        self.registry = registry
        self.store = registry.store
        self.settings = settings or Settings()

    def sync_memory(
        self,
        memory_id: str,
        target_agent_id: str,
        *,
        fail: bool = False,
        source_agent_id: str = "",
    ) -> dict[str, Any]:
        memory = self.registry.get_memory(memory_id)
        if memory is None:
            return {"status": "failed", "error": "unknown memory"}
        if self.registry.get_agent(target_agent_id) is None:
            return {"status": "failed", "error": "unknown target agent"}
        completed = self.store.rows(
            "dist_sync_operations",
            {"memory_id": memory_id, "target_agent": target_agent_id, "status": "COMPLETED"},
            limit=1,
        )
        if completed:
            return {**completed[0], "duplicate": True}
        idempotency_key = f"{memory_id}:{memory.version}:{target_agent_id}"
        existing = self.store.rows(
            "dist_sync_operations", {"idempotency_key": idempotency_key}, limit=1
        )
        if existing and existing[0]["status"] != "FAILED":
            return {**existing[0], "duplicate": True}
        if existing:
            retry_count = len(
                self.store.rows("dist_sync_operations", {"memory_id": memory_id}, limit=1000)
            )
            idempotency_key = f"{idempotency_key}:retry{retry_count}"
        op_id = f"SYN_{self.store.next_sequence('dist_sync'):06d}"
        self.registry.events.emit(
            "MEMORY_SYNC_STARTED",
            {"memory_id": memory_id, "target": target_agent_id, "version": memory.version},
        )
        attempts = 0
        status = "FAILED"
        error = "retry exhausted"
        while attempts < self.settings.distributed_sync_retries:
            attempts += 1
            if not fail:
                status = "COMPLETED"
                error = ""
                break
        record = {
            "op_id": op_id, "memory_id": memory_id,
            "source_agent": source_agent_id or memory.owner_agent_id,
            "target_agent": target_agent_id, "operation": "SYNC",
            "status": status, "attempts": attempts,
            "idempotency_key": idempotency_key, "error": error,
            "created_at": utc_now(),
            "completed_at": utc_now() if status == "COMPLETED" else "",
            "metadata_json": {"version": memory.version},
        }
        self.store.insert("dist_sync_operations", **record)
        if status == "COMPLETED":
            self.registry.set_sync_state(memory_id, "SYNCED")
            self.registry.events.emit(
                "MEMORY_SYNC_COMPLETED",
                {"memory_id": memory_id, "target": target_agent_id},
            )
        else:
            self.registry.events.emit(
                "MEMORY_SYNC_FAILED",
                {"memory_id": memory_id, "target": target_agent_id, "error": error},
            )
        return {**record, "duplicate": False}

    def retry_pending(self, fail: bool = False) -> list[dict[str, Any]]:
        failed = self.store.rows(
            "dist_sync_operations", {"status": "FAILED"}, limit=1000
        )
        results = []
        for row in failed:
            results.append(
                self.sync_memory(
                    row["memory_id"], row["target_agent"], fail=fail,
                    source_agent_id=row["source_agent"],
                )
            )
        return results

    def status(self, memory_id: str) -> list[dict[str, Any]]:
        return self.store.rows(
            "dist_sync_operations", {"memory_id": memory_id}, limit=100
        )

    def statistics(self) -> dict[str, Any]:
        rows = self.store.rows("dist_sync_operations", limit=10000)
        return {
            "operations": len(rows),
            "completed": sum(1 for r in rows if r["status"] == "COMPLETED"),
            "failed": sum(1 for r in rows if r["status"] == "FAILED"),
            "duplicates": sum(1 for r in rows if r.get("duplicate")),
            "attempts": sum(r.get("attempts", 0) for r in rows),
        }
