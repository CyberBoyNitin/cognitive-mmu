"""Authoritative registry for original media assets."""
from __future__ import annotations

import hashlib
import mimetypes
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.config import Settings
from ..core.exceptions import CognitiveMMUError
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore


@dataclass
class MediaAsset:
    asset_id: str
    tenant_id: str
    session_id: str
    source_type: str
    media_type: str
    mime_type: str
    file_size: int
    checksum: str
    storage_location: str
    original_filename: str
    created_at: str
    captured_at: str = ""
    ingestion_status: str = "REGISTERED"
    retention_policy: str = "inherit"
    access_permissions: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


class AssetRegistry:
    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.root = Path(self.settings.media_storage_path)
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def checksum(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def register_asset(
        self,
        data: bytes,
        original_filename: str,
        media_type: str,
        *,
        tenant_id: str = "default",
        session_id: str = "",
        source_type: str = "upload",
        captured_at: str = "",
        metadata: dict[str, Any] | None = None,
        access_permissions: dict[str, Any] | None = None,
    ) -> MediaAsset:
        checksum = self.checksum(data)
        existing = self.deduplicate_asset(checksum, tenant_id)
        if existing:
            return existing
        asset_id = f"AST_{self.store.next_sequence('media_asset'):06d}"
        mime = mimetypes.guess_type(original_filename)[0] or "application/octet-stream"
        destination = self.root / tenant_id / asset_id
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / Path(original_filename).name
        path.write_bytes(data)
        asset = MediaAsset(
            asset_id=asset_id, tenant_id=tenant_id, session_id=session_id,
            source_type=source_type, media_type=media_type, mime_type=mime,
            file_size=len(data), checksum=checksum, storage_location=str(path),
            original_filename=original_filename, created_at=utc_now(),
            captured_at=captured_at,
            retention_policy=self.settings.media_default_retention_policy,
            access_permissions=access_permissions or {"default": "read"},
            metadata=metadata or {},
        )
        self._save(asset)
        return asset

    def _save(self, asset: MediaAsset) -> None:
        data = asset.to_dict()
        data["access_permissions_json"] = data.pop("access_permissions")
        data["metadata_json"] = data.pop("metadata")
        self.store.insert("media_assets", **data)

    def get_asset(self, asset_id: str) -> MediaAsset | None:
        row = self.store.get("media_assets", "asset_id", asset_id)
        if not row:
            return None
        fields = {key: row[key] for key in MediaAsset.__dataclass_fields__ if key in row}
        return MediaAsset(**fields)

    def update_asset_metadata(self, asset_id: str, **fields: Any) -> bool:
        allowed = {"metadata", "captured_at", "ingestion_status", "access_permissions"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        return self.store.update("media_assets", "asset_id", asset_id, **updates)

    def verify_asset(self, asset_id: str) -> bool:
        asset = self.get_asset(asset_id)
        if asset is None:
            return False
        path = Path(asset.storage_location)
        return path.is_file() and self.checksum(path.read_bytes()) == asset.checksum

    def deduplicate_asset(self, checksum: str, tenant_id: str = "default") -> MediaAsset | None:
        rows = self.store.rows(
            "media_assets", {"checksum": checksum, "tenant_id": tenant_id}, limit=1
        )
        if not rows:
            return None
        fields = {key: rows[0][key] for key in MediaAsset.__dataclass_fields__ if key in rows[0]}
        return MediaAsset(**fields)

    def delete_asset(self, asset_id: str) -> bool:
        asset = self.get_asset(asset_id)
        if asset is None:
            return False
        path = Path(asset.storage_location)
        if path.is_file():
            path.unlink()
        for table, key in (
            ("evidence_units", "asset_id"),
        ):
            for row in self.store.rows(table, {key: asset_id}, limit=10000):
                self.store.delete(table, "evidence_id", row["evidence_id"])
        self.store.delete("media_assets", "asset_id", asset_id)
        self.store.audit(
            "MULTIMODAL_ASSET_DELETED",
            {"asset_id": asset_id, "derived_removed": True},
            utc_now(),
        )
        return True

    def get_asset_lineage(self, asset_id: str) -> dict[str, Any]:
        evidence = self.store.rows("evidence_units", {"asset_id": asset_id}, limit=1000)
        return {
            "asset": self.get_asset(asset_id).to_dict() if self.get_asset(asset_id) else {},
            "evidence": evidence,
        }

    def list_assets(self, tenant_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        return self.store.rows(
            "media_assets", {"tenant_id": tenant_id} if tenant_id else None,
            "created_at DESC", limit,
        )
