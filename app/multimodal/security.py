"""Upload validation, MIME checks and SSRF-safe remote URL policy."""
from __future__ import annotations

import ipaddress
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ..core.config import Settings
from ..core.exceptions import CognitiveMMUError

ALLOWED_EXTENSIONS = {
    "image": {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"},
    "audio": {".wav", ".mp3", ".flac", ".ogg", ".m4a"},
    "video": {".mp4", ".mov", ".avi", ".mkv", ".webm"},
    "document": {".pdf", ".txt", ".md", ".json", ".csv"},
    "structured": {".json", ".csv", ".yaml", ".yml"},
}
_MAGIC = {
    b"\x89PNG\r\n\x1a\n": "image",
    b"\xff\xd8\xff": "image",
    b"RIFF": "audio/video",
    b"\x00\x00\x00\x18ftyp": "video",
    b"\x00\x00\x00\x20ftyp": "video",
    b"%PDF-": "document",
}


class MediaSecurity:
    def __init__(self, settings: Settings | None = None, url_allowlist: list[str] | None = None) -> None:
        self.settings = settings or Settings()
        self.url_allowlist = url_allowlist or []

    def validate_upload(self, filename: str, data: bytes, media_type: str) -> None:
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS.get(media_type, set()):
            raise CognitiveMMUError(f"Unsupported {media_type} extension: {suffix}")
        limits = {
            "image": self.settings.max_image_size_mb,
            "audio": self.settings.max_audio_size_mb,
            "video": self.settings.max_video_size_mb,
            "document": self.settings.max_image_size_mb,
            "structured": self.settings.max_image_size_mb,
        }
        limit = limits.get(media_type, self.settings.max_image_size_mb) * 1024 * 1024
        if len(data) > limit:
            raise CognitiveMMUError(f"{media_type} exceeds {limit} byte limit")
        if not data:
            raise CognitiveMMUError("empty upload")
        if any(data.startswith(sig) for sig in _MAGIC):
            return
        # Plain text/JSON/CSV documents are valid without binary magic.
        if media_type in {"document", "structured"} and suffix in {".txt", ".md", ".json", ".csv", ".yaml", ".yml"}:
            try:
                data[:4096].decode("utf-8")
            except UnicodeDecodeError as exc:
                raise CognitiveMMUError("document is not UTF-8 text") from exc
            return
        raise CognitiveMMUError("file content does not match declared media type")

    def validate_remote_url(self, url: str) -> bool:
        """Deny by default: explicit host allowlist, HTTPS only, no private IP."""
        try:
            parsed = urlparse(url)
        except Exception:
            return False
        if parsed.scheme != "https" or not parsed.hostname:
            return False
        host = parsed.hostname.lower()
        if self.url_allowlist and host not in [h.lower() for h in self.url_allowlist]:
            return False
        try:
            address = ipaddress.ip_address(host)
            if address.is_private or address.is_loopback or address.is_link_local:
                return False
        except ValueError:
            pass  # hostname; allowlist still applies
        return bool(self.url_allowlist)  # no allowlist = no remote fetch
