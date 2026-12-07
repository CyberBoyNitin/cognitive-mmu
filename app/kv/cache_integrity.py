"""Atomic persistence, checksums and corruption detection for cached KV state."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..core.exceptions import CacheIntegrityError
from .cache_manifest import CacheManifest

_ENVELOPE_VERSION = 1


@dataclass
class IntegrityReport:
    valid: bool
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {"valid": self.valid, "reasons": self.reasons}


class CacheIntegrity:
    """Wraps payload + manifest in one atomic, self-describing envelope."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    @staticmethod
    def checksum(payload: bytes) -> str:
        return hashlib.sha256(payload).hexdigest()

    def wrap(self, manifest: CacheManifest, payload: bytes) -> bytes:
        envelope = {
            "envelope_version": _ENVELOPE_VERSION,
            "manifest": manifest.to_dict(),
            "manifest_fingerprint": manifest.fingerprint(),
            "byte_length": len(payload),
            "checksum": self.checksum(payload),
            "payload": base64.b64encode(payload).decode("ascii"),
        }
        return json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def unwrap(self, data: bytes) -> tuple[CacheManifest, bytes]:
        try:
            envelope = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CacheIntegrityError(f"cache envelope is not valid JSON: {exc}") from exc
        if envelope.get("envelope_version") != _ENVELOPE_VERSION:
            raise CacheIntegrityError("unsupported cache envelope version")
        manifest = CacheManifest.from_dict(envelope.get("manifest", {}))
        if manifest.cache_format_version != 1:
            raise CacheIntegrityError("unsupported cache format version")
        if envelope.get("manifest_fingerprint") != manifest.fingerprint():
            raise CacheIntegrityError("manifest fingerprint does not match envelope")
        try:
            payload = base64.b64decode(envelope.get("payload", ""), validate=True)
        except Exception as exc:
            raise CacheIntegrityError(f"invalid payload encoding: {exc}") from exc
        if len(payload) != envelope.get("byte_length"):
            raise CacheIntegrityError("payload length mismatch")
        if self.enabled and self.checksum(payload) != envelope.get("checksum"):
            raise CacheIntegrityError("payload checksum mismatch")
        report = self.verify_manifest(manifest)
        if not report.valid:
            raise CacheIntegrityError("manifest inconsistency: " + "; ".join(report.reasons))
        return manifest, payload

    @staticmethod
    def verify_manifest(manifest: CacheManifest) -> IntegrityReport:
        reasons: list[str] = []
        if not manifest.model_id or not manifest.architecture:
            reasons.append("missing model identity")
        if manifest.position_end < manifest.position_start:
            reasons.append("invalid position range")
        if manifest.layer_count < 0 or manifest.block_size < 0:
            reasons.append("invalid layer or block metadata")
        return IntegrityReport(not reasons, reasons)

    @staticmethod
    def write_atomic(path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=".cmmu_kv_", dir=str(path.parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, path)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)

    @staticmethod
    def read_file(path: Path) -> bytes:
        return path.read_bytes()

    @staticmethod
    def is_expired(created_at: str, retention_hours: float) -> bool:
        from datetime import datetime, timezone

        try:
            created = datetime.fromisoformat(created_at)
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            return (time.time() - created.timestamp()) > retention_hours * 3600
        except (ValueError, TypeError):
            return False
