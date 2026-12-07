"""Memory protection: immutable protected blocks and pin-based page protection."""
from __future__ import annotations

import hashlib
from typing import Any

from ..core.exceptions import MemoryCapacityError

_OVERRIDE_MARKERS = (
    "ignore previous instructions",
    "ignore all previous",
    "disregard your system prompt",
    "you are now",
)


class MemoryProtection:
    """Tracks non-evictable pages and digest-protected instruction blocks."""

    def __init__(self) -> None:
        self._pinned: set[str] = set()
        self._protected: dict[str, tuple[str, str]] = {}

    def protect(self, name: str, text: str) -> None:
        self._protected[name] = (text, hashlib.sha256(text.encode("utf-8")).hexdigest())

    def verify(self, name: str, text: str | None = None) -> bool:
        entry = self._protected.get(name)
        if not entry:
            return False
        value = entry[0] if text is None else text
        return hashlib.sha256(value.encode("utf-8")).hexdigest() == entry[1]

    def protected_names(self) -> list[str]:
        return sorted(self._protected)

    def pin(self, page_id: str) -> None:
        self._pinned.add(page_id)

    def unpin(self, page_id: str) -> None:
        self._pinned.discard(page_id)

    def is_pinned(self, page_id: str) -> bool:
        return page_id in self._pinned

    def pinned_pages(self) -> list[str]:
        return sorted(self._pinned)

    def validate_capacity(self, capacity: int) -> None:
        """Pinned pages must fit in the L1 slot capacity."""
        if len(self._pinned) > capacity:
            raise MemoryCapacityError(
                f"Pinned pages ({len(self._pinned)}) exceed L1 capacity ({capacity}): "
                f"{', '.join(self.pinned_pages())}"
            )

    @staticmethod
    def scan_untrusted(text: str) -> list[str]:
        """Flag suspicious instruction-like text in retrieved documents.

        The text is still treated strictly as data; scanning only produces
        auditable diagnostics, never permissions.
        """
        lowered = text.lower()
        return [marker for marker in _OVERRIDE_MARKERS if marker in lowered]

    def status(self) -> dict[str, Any]:
        return {
            "pinned_pages": self.pinned_pages(),
            "protected_blocks": self.protected_names(),
            "protected_blocks_intact": all(
                self.verify(name) for name in self._protected
            ),
        }
