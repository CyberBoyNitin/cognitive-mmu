"""Attention-independent semantic eviction heuristic.

EvictionPriority(p) =
      w_recency    * RecencyPenalty(p)
    + w_frequency  * FrequencyPenalty(p)
    + w_relevance  * RelevancePenalty(p)
    + w_importance * ImportancePenalty(p)

All penalties are in [0, 1]; higher priority is evicted first.

  RecencyPenalty    = 1 - exp(-age_seconds / tau)          (older -> higher)
  FrequencyPenalty  = 1 / (1 + log(1 + access_count))      (rarer -> higher)
  RelevancePenalty  = 1 - min(1, descriptor_overlap)       (less relevant -> higher)
  ImportancePenalty = 1 - clamp(metadata['importance'],0,1) (less important -> higher)

v0.1 has no access to transformer attention scores; this is explicitly a
heuristic. Pinned pages, protected pages and current inference dependencies are
never candidates. Ties break on (page_index, page_id) for determinism.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Any

from ..core.config import Settings
from .page import Page, utc_now
from .page_table import SemanticPageTable

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]*|\d+")


@dataclass
class EvictionDecision:
    page_id: str
    score: float
    components: dict[str, float]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "score": round(self.score, 6),
            "components": {k: round(v, 6) for k, v in self.components.items()},
            "reason": self.reason,
        }


@dataclass
class EvictionEvent:
    page_id: str
    reason: str
    previous_residency: str
    score: float
    timestamp: str
    score_components: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "reason": self.reason,
            "previous_residency": self.previous_residency,
            "score": round(self.score, 6),
            "timestamp": self.timestamp,
            "score_components": self.score_components,
        }


class SemanticEvictionEngine:
    def __init__(self, settings: Settings, page_table: SemanticPageTable) -> None:
        self.settings = settings
        self.page_table = page_table
        self.events: list[EvictionEvent] = []

    def score(self, page: Page, query: str = "", now: float | None = None) -> EvictionDecision:
        now = now if now is not None else time.time()
        age = max(0.0, now - _parse_age(page.last_accessed))
        recency = 1.0 - math.exp(-age / max(1.0, self.settings.recency_tau_seconds))
        frequency = 1.0 / (1.0 + math.log1p(max(0, page.access_count)))

        query_terms = {t.lower() for t in _TOKEN_RE.findall(query)}
        desc_terms = {t.lower() for t in _TOKEN_RE.findall(page.descriptor)}
        overlap = len(query_terms & desc_terms) / max(1, len(query_terms))
        relevance = 1.0 - min(1.0, overlap)

        importance = float(page.metadata.get("importance", 0.5))
        importance = min(1.0, max(0.0, importance))
        importance_penalty = 1.0 - importance

        components = {
            "recency": recency,
            "frequency": frequency,
            "relevance": relevance,
            "importance": importance_penalty,
        }
        score = (
            self.settings.eviction_w_recency * recency
            + self.settings.eviction_w_frequency * frequency
            + self.settings.eviction_w_relevance * relevance
            + self.settings.eviction_w_importance * importance_penalty
        )
        return EvictionDecision(
            page_id=page.page_id,
            score=score,
            components=components,
            reason="memory_pressure",
        )

    def select_victim(
        self,
        pages: list[Page],
        query: str = "",
        protected_ids: set[str] | None = None,
        dependencies: set[str] | None = None,
    ) -> EvictionDecision | None:
        protected_ids = protected_ids or set()
        dependencies = dependencies or set()
        candidates = []
        for page in pages:
            if page.is_pinned or page.page_id in protected_ids or page.page_id in dependencies:
                continue
            candidates.append(self.score(page, query))
        if not candidates:
            return None
        by_id = {p.page_id: p for p in pages}
        candidates.sort(
            key=lambda decision: (
                -decision.score,
                by_id[decision.page_id].page_index,
                decision.page_id,
            )
        )
        return candidates[0]

    def record(self, page: Page, decision: EvictionDecision) -> EvictionEvent:
        event = EvictionEvent(
            page_id=page.page_id,
            reason=decision.reason,
            previous_residency=page.residency,
            score=decision.score,
            timestamp=utc_now(),
            score_components=decision.components,
        )
        self.events.append(event)
        return event


def _parse_age(timestamp: str) -> float:
    from datetime import datetime, timezone

    try:
        dt = datetime.fromisoformat(timestamp)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except (ValueError, TypeError):
        return time.time()
