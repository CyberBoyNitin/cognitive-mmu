"""Contradiction and memory drift detection with historical preservation."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..core.config import Settings

_VERSION_RE = re.compile(r"\bv?(\d+(?:\.\d+)*)\b")
_NEGATION_RE = re.compile(
    r"\b(not|no longer|deprecated|replaced|migrated|removed|obsolete)\b", re.I
)


@dataclass
class DriftReport:
    memory_id: str
    category: str
    detected: bool
    reasons: list[str]
    preserve_original: bool = True

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


class DriftDetector:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()

    def detect(self, memory: dict[str, Any], new_claim: str, source_id: str = "") -> DriftReport:
        reasons: list[str] = []
        old = str(memory.get("content_preview", ""))
        category = "NONE"
        old_versions = _VERSION_RE.findall(old)
        new_versions = _VERSION_RE.findall(new_claim)
        if old_versions and new_versions and old_versions[0] != new_versions[0]:
            category = "VERSION_MISMATCH"
            reasons.append(
                f"version changed from {old_versions[0]} to {new_versions[0]} "
                "(preserve historical claim)"
            )
        elif (
            _NEGATION_RE.search(new_claim) and not _NEGATION_RE.search(old)
        ) or (
            _NEGATION_RE.search(old) and not _NEGATION_RE.search(new_claim)
        ):
            category = "DIRECT_CONTRADICTION"
            reasons.append("new claim contradicts stored negation/assertion")
        elif source_id and memory.get("source_id") and source_id != memory["source_id"]:
            category = "SOURCE_DISAGREEMENT"
            reasons.append("new claim originates from a different source")
        elif new_claim.lower() == old.lower():
            category = "DUPLICATE"
            reasons.append("new claim duplicates stored claim")
        else:
            old_terms = set(re.findall(r"\w+", old.lower()))
            new_terms = set(re.findall(r"\w+", new_claim.lower()))
            overlap = len(old_terms & new_terms) / max(1, len(old_terms | new_terms))
            if 0 < overlap < 0.5:
                category = "PARTIAL_CONTRADICTION"
                reasons.append(f"partial term overlap {overlap:.2f}")
        return DriftReport(
            memory_id=memory.get("memory_id", ""), category=category,
            detected=category not in {"NONE", "DUPLICATE"}, reasons=reasons,
        )
