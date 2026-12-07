"""Virtual address registry and auditable semantic-page ↔ execution-cache map."""
from __future__ import annotations

import json
from typing import Any, Callable

from ..core.exceptions import CacheStateError
from ..memory.page_store import PageStore
from ..memory.page import utc_now
from .cache_handle import KVCacheAddress, KVCacheHandle
from .cache_manifest import CacheManifest
from .cache_types import CacheState, StorageTier

EventFn = Callable[[str, dict[str, Any]], None]


class CacheRegistry:
    def __init__(self, store: PageStore, event_fn: EventFn | None = None) -> None:
        self.store = store
        self.event_fn = event_fn
        self._handles: dict[str, KVCacheHandle] = {}
        self._manifests: dict[str, CacheManifest] = {}
        for row in store.list_kv_objects(limit=1000):
            manifest = CacheManifest.from_dict(json.loads(row["manifest_json"]))
            handle = KVCacheHandle(
                cache_address=KVCacheAddress.parse(row["cache_address"]),
                object_id=row["object_id"],
                cache_key=row["cache_key"],
                token_fingerprint=manifest.token_fingerprint,
                prefix_fingerprint=manifest.prefix_fingerprint,
                model_fingerprint=manifest.weight_fingerprint,
                position_start=manifest.position_start,
                position_end=manifest.position_end,
                tier=StorageTier(row["tier"]),
                state=CacheState(row["state"]),
                session_id=row["session_id"],
                tenant_id=row["tenant_id"],
                byte_size=row["byte_size"],
                created_at=row["created_at"],
                last_accessed=row["last_accessed"],
                reuse_count=row["reuse_count"],
                version=row["version"],
                metadata=json.loads(row["metadata_json"] or "{}"),
            )
            self._handles[str(handle.cache_address)] = handle
            self._manifests[str(handle.cache_address)] = manifest

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.event_fn:
            self.event_fn(event_type, payload)

    def allocate_cache_address(self) -> KVCacheAddress:
        return KVCacheAddress.from_sequence(self.store.next_sequence("kv_cache_address"))

    def register_cache_object(
        self,
        handle: KVCacheHandle,
        manifest: CacheManifest,
        semantic_page_ids: list[str] | None = None,
    ) -> KVCacheHandle:
        address = str(handle.cache_address)
        handle.semantic_page_ids = list(semantic_page_ids or handle.semantic_page_ids)
        now = utc_now()
        handle.created_at = handle.created_at or now
        handle.last_accessed = now
        record = {
            "cache_address": address,
            "object_id": handle.object_id,
            "cache_key": handle.cache_key,
            "manifest_json": json.dumps(manifest.to_dict(), sort_keys=True),
            "state": handle.state.value,
            "tier": handle.tier.value,
            "byte_size": handle.byte_size,
            "session_id": handle.session_id,
            "tenant_id": handle.tenant_id,
            "created_at": handle.created_at,
            "last_accessed": handle.last_accessed,
            "reuse_count": handle.reuse_count,
            "version": handle.version,
            "metadata_json": json.dumps(handle.metadata, sort_keys=True),
        }
        self.store.save_kv_object(record)
        self._handles[address] = handle
        self._manifests[address] = manifest
        self._emit(
            "KV_CACHE_REGISTERED",
            {
                "cache_address": address,
                "object_id": handle.object_id,
                "tier": handle.tier.value,
                "byte_size": handle.byte_size,
                "model_fingerprint": handle.model_fingerprint,
            },
        )
        return handle

    def get_handle(self, address: str) -> KVCacheHandle | None:
        handle = self._handles.get(address)
        if handle is None:
            row = self.store.get_kv_object(address)
            if row is None:
                return None
            handle = KVCacheHandle(
                cache_address=KVCacheAddress.parse(address),
                object_id=row["object_id"], cache_key=row["cache_key"],
                token_fingerprint="", prefix_fingerprint="", model_fingerprint="",
                position_start=0, position_end=0,
                tier=StorageTier(row["tier"]), state=CacheState(row["state"]),
                session_id=row["session_id"], tenant_id=row["tenant_id"],
                byte_size=row["byte_size"], created_at=row["created_at"],
                last_accessed=row["last_accessed"], reuse_count=row["reuse_count"],
                version=row["version"], metadata=json.loads(row["metadata_json"] or "{}"),
            )
            self._handles[address] = handle
        return handle

    def get_manifest(self, address: str) -> CacheManifest | None:
        if address in self._manifests:
            return self._manifests[address]
        row = self.store.get_kv_object(address)
        if row is None:
            return None
        manifest = CacheManifest.from_dict(json.loads(row["manifest_json"]))
        self._manifests[address] = manifest
        return manifest

    def update_handle(self, handle: KVCacheHandle, manifest: CacheManifest | None = None) -> None:
        address = str(handle.cache_address)
        self._handles[address] = handle
        if manifest is not None:
            self._manifests[address] = manifest
        row = self.store.get_kv_object(address)
        if row is None:
            return
        self.store.save_kv_object(
            {
                "cache_address": address,
                "object_id": handle.object_id,
                "cache_key": handle.cache_key,
                "manifest_json": json.dumps(
                    (manifest or self.get_manifest(address) or CacheManifest(
                        architecture="unknown", model_id="unknown"
                    )).to_dict(),
                    sort_keys=True,
                ),
                "state": handle.state.value,
                "tier": handle.tier.value,
                "byte_size": handle.byte_size,
                "session_id": handle.session_id,
                "tenant_id": handle.tenant_id,
                "created_at": handle.created_at,
                "last_accessed": handle.last_accessed,
                "reuse_count": handle.reuse_count,
                "version": handle.version,
                "metadata_json": json.dumps(handle.metadata, sort_keys=True),
            }
        )

    def unregister_cache_object(self, address: str) -> bool:
        self._handles.pop(address, None)
        self._manifests.pop(address, None)
        removed = self.store.delete_kv_object(address)
        self._emit("KV_CACHE_UNREGISTERED", {"cache_address": address, "removed": removed})
        return removed

    def get_cache_residency(self, address: str) -> str | None:
        handle = self.get_handle(address)
        return handle.tier.value if handle else None

    def get_cache_metadata(self, address: str) -> dict[str, Any] | None:
        handle = self.get_handle(address)
        if handle is None:
            return None
        data = handle.to_dict()
        manifest = self.get_manifest(address)
        data["manifest"] = manifest.to_dict() if manifest else {}
        return data

    def validate_cache_reference(self, address: str) -> tuple[bool, str]:
        handle = self.get_handle(address)
        if handle is None:
            return False, "unknown cache address"
        if handle.state in {
            CacheState.INVALID, CacheState.EXPIRED, CacheState.ERROR, CacheState.EVICTED,
        }:
            return False, f"cache state {handle.state.value} is not reusable"
        if self.get_manifest(address) is None:
            return False, "missing compatibility manifest"
        return True, "reference valid"

    def next_object_id(self) -> str:
        return f"OBJ_{self.store.next_sequence('kv_cache_object'):06d}"

    # -- materialization mapping -------------------------------------------
    def register_materialization(
        self,
        materialization_id: str,
        cache_address: str,
        prompt_fingerprint: str,
        session_id: str,
        task_id: str,
        page_ids: list[str],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.store.save_materialization(
            {
                "materialization_id": materialization_id,
                "cache_address": cache_address,
                "prompt_fingerprint": prompt_fingerprint,
                "session_id": session_id,
                "task_id": task_id,
                "page_ids": list(page_ids),
                "created_at": utc_now(),
                "metadata": metadata or {},
            }
        )
        for page_id in set(page_ids):
            self.store.associate_page(page_id, materialization_id, cache_address)

    def associate_semantic_page(self, page_id: str, materialization_id: str, cache_address: str) -> None:
        self.store.associate_page(page_id, materialization_id, cache_address)

    def get_cache_for_materialization(
        self, prompt_fingerprint: str, session_id: str | None = None
    ) -> list[dict[str, Any]]:
        rows = self.store.list_materializations(prompt_fingerprint=prompt_fingerprint)
        if session_id:
            rows = [row for row in rows if row["session_id"] == session_id]
        return rows

    def get_materialization_history(self, page_id: str) -> list[dict[str, Any]]:
        associations = self.store.list_page_associations(page_id)
        rows = self.store.list_materializations(limit=1000)
        by_id = {row["materialization_id"]: row for row in rows}
        return [
            {**by_id[a["materialization_id"]], "cache_address": a["cache_address"]}
            for a in associations if a["materialization_id"] in by_id
        ]

    def invalidate_materialization(self, materialization_id: str) -> None:
        self.store.delete_materialization(materialization_id)
        self._emit("KV_MATERIALIZATION_INVALIDATED", {"materialization_id": materialization_id})

    def find_by_key(self, cache_key: str) -> list[KVCacheHandle]:
        matches = []
        for row in self.store.list_kv_objects(limit=2000):
            if row["cache_key"] == cache_key:
                handle = self.get_handle(row["cache_address"])
                if handle is not None:
                    matches.append(handle)
        return matches

    def list_objects(self) -> list[KVCacheHandle]:
        return [self.get_handle(address) for address in sorted(self._handles)]
