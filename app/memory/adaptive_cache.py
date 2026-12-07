"""Adaptive L2/L1 cache policy with admission control and anti-thrashing.

v0.1's SemanticEvictionEngine remains intact; this policy is an optional layer
that adds admission decisions, tiering, usefulness tracking and hysteresis.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Iterable

from ..core.config import Settings
from .eviction import EvictionDecision
from .page import Page, utc_now

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]*|\d+")
EventFn = Callable[[str, dict[str, Any]], None]


@dataclass
class AdmissionDecision:
    page_id: str
    admitted: bool
    tier: str
    value: float
    reason: str
    components: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "admitted": self.admitted,
            "tier": self.tier,
            "value": round(self.value, 6),
            "reason": self.reason,
            "components": {k: round(v, 6) for k, v in self.components.items()},
        }


def _age(timestamp: str) -> float:
    try:
        parsed = datetime.fromisoformat(timestamp)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return max(0.0, time.time() - parsed.timestamp())
    except (ValueError, TypeError):
        return float("inf")


class AdaptiveCache:
    def __init__(
        self,
        settings: Settings | None = None,
        learning: Any = None,
        page_graph: Any = None,
        store: Any = None,
        weights: dict[str, float] | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.learning = learning
        self.page_graph = page_graph
        self.store = store
        self.weights = {
            "recency": 0.8, "frequency": 1.0, "relevance": 1.2,
            "usefulness": 1.5, "prefetch": 0.7, "relationship": 0.6,
            "reload_cost": 0.3, "importance": 0.5,
        }
        if weights:
            self.weights.update(weights)
        self.protected_pages: set[str] = set()
        self.probationary_pages: set[str] = set()
        self.speculative_pages: set[str] = set()
        self.eviction_times: dict[str, list[float]] = {}
        self.recent_evictions: list[str] = []
        self.thrashing_events: list[dict[str, Any]] = []
        self.cooldown_until = 0.0
        self.counters: dict[str, int] = {
            "admitted": 0, "rejected": 0, "promoted": 0,
            "demoted": 0, "released": 0, "evicted": 0,
        }
        self.event_fn: EventFn | None = None

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.event_fn:
            self.event_fn(event_type, payload)

    def calculate_cache_value(
        self,
        page: Page,
        query: str = "",
        prediction_score: float | None = None,
    ) -> tuple[float, dict[str, float]]:
        recency = math.exp(-_age(page.last_accessed) / max(1.0, self.settings.recency_tau_seconds))
        frequency = 1.0 / (1.0 + math.log1p(max(0, page.access_count)))
        query_terms = {t.lower() for t in _TOKEN_RE.findall(query)}
        desc_terms = {t.lower() for t in _TOKEN_RE.findall(page.descriptor)}
        relevance = (
            len(query_terms & desc_terms) / len(query_terms) if query_terms else 0.0
        )
        usefulness = self.learning.calculate_page_utility(page.page_id) if self.learning else 0.0
        prefetch_value = 0.0
        if self.store is not None and hasattr(self.store, "list_prefetch_outcomes"):
            outcomes = [
                o for o in self.store.list_prefetch_outcomes(limit=500)
                if o["page_id"] == page.page_id
            ]
            if outcomes:
                prefetch_value = sum(1 for o in outcomes if o["used"]) / len(outcomes)
        relationship = 0.0
        if self.settings.enable_page_graph and self.page_graph is not None:
            edges = self.page_graph.get_related_pages(page.page_id, min_score=0.1)
            relationship = max((e.score for e in edges), default=0.0)
        reload_cost = min(1.0, page.token_count / max(1, self.settings.page_size))
        importance = float(page.metadata.get("importance", 0.5))
        importance = min(1.0, max(0.0, importance))
        components = {
            "recency": recency,
            "frequency": frequency,
            "relevance": min(1.0, relevance),
            "usefulness": min(1.0, usefulness),
            "prefetch": min(1.0, max(prefetch_value, prediction_score or 0.0)),
            "relationship": relationship,
            "reload_cost": reload_cost,
            "importance": importance,
        }
        value = sum(self.weights[k] * v for k, v in components.items()) / sum(
            self.weights.values()
        )
        return min(1.0, value), components

    def admit_page(
        self,
        page: Page,
        tier: str = "warm",
        query: str = "",
        prediction_score: float | None = None,
        protected_ids: set[str] | None = None,
    ) -> AdmissionDecision:
        """Decide whether a page deserves admission into a cache tier."""
        protected_ids = protected_ids or set()
        value, components = self.calculate_cache_value(page, query, prediction_score)
        if page.is_pinned or page.page_id in protected_ids:
            self.protected_pages.add(page.page_id)
            decision = AdmissionDecision(page.page_id, True, "pinned", value, "pinned", components)
        elif self.is_thrashing() and tier == "speculative":
            decision = AdmissionDecision(
                page.page_id, False, tier, value,
                "thrashing_cooldown_blocks_speculation", components,
            )
        elif tier == "speculative":
            threshold = self.settings.prediction_threshold * 0.5
            if value < threshold and (prediction_score or 0.0) < threshold:
                decision = AdmissionDecision(
                    page.page_id, False, tier, value, "low_speculative_value", components
                )
            else:
                self.speculative_pages.add(page.page_id)
                decision = AdmissionDecision(page.page_id, True, tier, value, "speculative", components)
        else:
            if page.access_count >= self.settings.cache_protected_min_accesses:
                self.protected_pages.add(page.page_id)
                decision = AdmissionDecision(
                    page.page_id, True, "protected", value, "repeatedly_useful", components
                )
            else:
                self.probationary_pages.add(page.page_id)
                decision = AdmissionDecision(
                    page.page_id, True, "probationary", value, "first_admission", components
                )
        self.counters["admitted" if decision.admitted else "rejected"] += 1
        self._emit("CACHE_ADMITTED" if decision.admitted else "CACHE_REJECTED", decision.to_dict())
        return decision

    def promote_page(self, page_id: str) -> None:
        self.speculative_pages.discard(page_id)
        self.probationary_pages.discard(page_id)
        self.protected_pages.add(page_id)
        self.counters["promoted"] += 1
        self._emit("PAGE_PROMOTED", {"page_id": page_id, "to": "L1"})

    def demote_page(self, page_id: str) -> None:
        self.protected_pages.discard(page_id)
        self.probationary_pages.add(page_id)
        self.counters["demoted"] += 1
        self._emit("PAGE_DEMOTED", {"page_id": page_id, "to": "L2"})

    def release_page(self, page_id: str, reason: str = "unused_speculation") -> None:
        self.speculative_pages.discard(page_id)
        self.probationary_pages.discard(page_id)
        self.protected_pages.discard(page_id)
        self.counters["released"] += 1
        self._emit("CACHE_RELEASED", {"page_id": page_id, "reason": reason})

    def select_eviction_candidate(
        self,
        pages: Iterable[Page],
        query: str = "",
        protected_ids: set[str] | None = None,
        dependencies: set[str] | None = None,
        tier: str = "l1",
    ) -> EvictionDecision | None:
        protected_ids = protected_ids or set()
        dependencies = dependencies or set()
        candidates = []
        for page in pages:
            if page.is_pinned or page.page_id in protected_ids or page.page_id in dependencies:
                continue
            if page.page_id in self.protected_pages and tier != "speculative":
                continue
            value, components = self.calculate_cache_value(page, query)
            cost = 1.0 - value
            candidates.append(
                (
                    EvictionDecision(
                        page_id=page.page_id, score=cost,
                        components=components,
                        reason=f"adaptive_cache_lowest_value_{tier}",
                    ),
                    page.page_index,
                    page.page_id,
                )
            )
        if not candidates:
            return None
        candidates.sort(key=lambda item: (-item[0].score, item[1], item[2]))
        return candidates[0][0]

    def record_eviction(self, page_id: str) -> None:
        now = time.time()
        self.eviction_times.setdefault(page_id, []).append(now)
        self.recent_evictions.append(page_id)
        self.recent_evictions = self.recent_evictions[-self.settings.thrashing_window :]
        self.eviction_times[page_id] = [
            t for t in self.eviction_times[page_id]
            if now - t <= self.settings.thrashing_window
        ]
        self.counters["evicted"] += 1
        repeated = len(self.eviction_times[page_id]) >= self.settings.thrashing_cycle_threshold
        recent = self.recent_evictions[-4:]
        oscillating = (
            len(recent) == 4 and recent[0] == recent[2] and recent[1] == recent[3]
            and recent[0] != recent[1]
        )
        if repeated or oscillating:
            event = {
                "page_id": page_id,
                "reason": "repeated_reload" if repeated else "oscillating_page_set",
                "cooldown_seconds": self.settings.speculation_cooldown_seconds,
                "timestamp": utc_now(),
            }
            self.thrashing_events.append(event)
            self.cooldown_until = now + self.settings.speculation_cooldown_seconds
            self._emit("MEMORY_THRASHING_DETECTED", event)

    def is_thrashing(self) -> bool:
        return time.time() < self.cooldown_until

    def get_cache_statistics(self) -> dict[str, Any]:
        return {
            **self.counters,
            "protected_pages": sorted(self.protected_pages),
            "probationary_pages": sorted(self.probationary_pages),
            "speculative_pages": sorted(self.speculative_pages),
            "thrashing_events": len(self.thrashing_events),
            "recent_thrashing_events": self.thrashing_events[-5:],
            "cooldown_active": self.is_thrashing(),
            "weights": dict(self.weights),
        }
