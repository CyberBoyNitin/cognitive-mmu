"""Unified memory retrieval with evidence, scope and provenance (v0.4)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..core.config import Settings
from .store import LifecycleStore

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*|\d+")
_TRUST = {
    "SOURCE_VERIFIED": 1.0, "HUMAN_APPROVED": 1.0, "USER_ASSERTED": 0.8,
    "TOOL_OBSERVED": 0.7, "SOURCE_UNVERIFIED": 0.4, "MODEL_INFERRED": 0.3,
    "MODEL_GENERATED": 0.1,
}


@dataclass
class MemoryRetrievalResult:
    memory_id: str
    memory_type: str
    content: str
    source_refs: list[str]
    evidence_status: str
    validity: dict[str, str]
    scope: str
    reason: str
    ranking_signals: dict[str, float]
    lifecycle_state: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id, "memory_type": self.memory_type,
            "content": self.content, "source_refs": self.source_refs,
            "evidence_status": self.evidence_status, "validity": self.validity,
            "scope": self.scope, "reason": self.reason,
            "ranking_signals": {k: round(v, 6) for k, v in self.ranking_signals.items()},
            "lifecycle_state": self.lifecycle_state, "score": round(self.score, 6),
        }


class MemoryRetrievalV3:
    def __init__(
        self,
        store: LifecycleStore,
        settings: Settings | None = None,
        hybrid: Any = None,
        page_graph: Any = None,
    ) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.hybrid = hybrid
        self.page_graph = page_graph
        self.calls = 0

    def _score(self, query: str, text: str, row: dict[str, Any]) -> tuple[float, dict[str, float]]:
        query_terms = {t.lower() for t in _TOKEN_RE.findall(query)}
        text_terms = {t.lower() for t in _TOKEN_RE.findall(text)}
        lexical = len(query_terms & text_terms) / max(1, len(query_terms))
        trust = _TRUST.get(
            row.get("evidence_status") or row.get("source_type", "SOURCE_UNVERIFIED"), 0.3
        )
        state_bonus = 1.0 if row.get("lifecycle_state") in {"ACTIVE", "VALIDATED", "CONSOLIDATED"} else 0.5
        signals = {"lexical": lexical, "trust": trust, "lifecycle": state_bonus}
        score = 0.6 * lexical + 0.25 * trust + 0.15 * state_bonus
        return score, signals

    def _result(self, row: dict[str, Any], memory_type: str, content: str, query: str) -> MemoryRetrievalResult:
        score, signals = self._score(query, content, row)
        reason = f"lexical+trust+lifecycle for {memory_type}"
        memory_id = (
            row.get("fact_id") or row.get("episode_id")
            or row.get("procedure_id") or row.get("event_id", "")
        )
        return MemoryRetrievalResult(
            memory_id=memory_id,
            memory_type=memory_type, content=content,
            source_refs=row.get("event_ids", row.get("supporting_event_ids", [])),
            evidence_status=row.get("evidence_status", "SOURCE_UNVERIFIED"),
            validity={
                "valid_from": row.get("valid_from", ""), "valid_until": row.get("valid_until", ""),
            },
            scope=row.get("scope", "session"), reason=reason,
            ranking_signals=signals,
            lifecycle_state=row.get("lifecycle_state", "OBSERVED"), score=score,
        )

    def _visible(self, row: dict[str, Any], scope: str | None, agent_scopes: list[str] | None) -> bool:
        if row.get("lifecycle_state") in {"DELETED", "QUARANTINED", "EXPIRED"}:
            return False
        memory_id = (
            row.get("fact_id") or row.get("episode_id")
            or row.get("procedure_id") or row.get("event_id")
        )
        if memory_id:
            state = self.store.get("memory_states", "memory_id", memory_id)
            if state and state.get("lifecycle_state") in {"DELETED", "QUARANTINED", "EXPIRED"}:
                return False
        row_scope = row.get("scope", "session")
        if scope and row_scope != scope:
            return False
        if agent_scopes and row_scope not in agent_scopes:
            return False
        return True

    def retrieve_semantic_facts(self, query: str, top_k: int = 8, **filters: Any) -> list[MemoryRetrievalResult]:
        self.calls += 1
        rows = self.store.rows("semantic_facts", limit=500)
        results = []
        for row in rows:
            if not self._visible(row, filters.get("scope"), filters.get("agent_scopes")):
                continue
            results.append(self._result(row, "SEMANTIC_FACT", row.get("statement", ""), query))
        return sorted(results, key=lambda r: (-r.score, r.memory_id))[:top_k]

    def retrieve_episodes(self, query: str, top_k: int = 8, **filters: Any) -> list[MemoryRetrievalResult]:
        self.calls += 1
        results = []
        for row in self.store.rows("episodes", limit=500):
            if not self._visible(row, filters.get("scope"), filters.get("agent_scopes")):
                continue
            results.append(self._result(row, "EPISODIC", row.get("summary", ""), query))
        return sorted(results, key=lambda r: (-r.score, r.memory_id))[:top_k]

    def retrieve_procedures(self, query: str, top_k: int = 8, **filters: Any) -> list[MemoryRetrievalResult]:
        self.calls += 1
        results = []
        for row in self.store.rows("procedures", limit=500):
            if row.get("lifecycle_state") != "VALIDATED":
                continue
            results.append(self._result(row, "PROCEDURAL", " ".join(row.get("steps", [])), query))
        return sorted(results, key=lambda r: (-r.score, r.memory_id))[:top_k]

    def retrieve_working_state(self, query: str, session_id: str) -> list[MemoryRetrievalResult]:
        events = self.store.rows(
            "memory_events", {"session_id": session_id}, "timestamp DESC", 50
        )
        results = [
            MemoryRetrievalResult(
                memory_id=row["event_id"], memory_type="WORKING",
                content=row.get("content_reference", ""),
                source_refs=[row.get("source_reference", "")],
                evidence_status="TOOL_OBSERVED", validity={}, scope="private_session",
                reason="recent working event", ranking_signals={"recency": 1.0},
                lifecycle_state="ACTIVE", score=1.0,
            )
            for row in events
        ]
        return results[:8]

    def retrieve_cross_session_context(self, query: str, top_k: int = 8) -> list[MemoryRetrievalResult]:
        if not self.settings.enable_cross_session_memory:
            return []
        return self.retrieve_semantic_facts(query, top_k=top_k)

    def retrieve_with_provenance(self, query: str, top_k: int = 8) -> list[dict[str, Any]]:
        """RRF fusion over semantic/episodic/procedural/page signals.

        Similarity never overrides provenance or scope: candidates are filtered
        by the same visibility rules before fusion.
        """
        lists = [
            self.retrieve_semantic_facts(query, top_k * 2),
            self.retrieve_episodes(query, top_k * 2),
            self.retrieve_procedures(query, top_k * 2),
        ]
        if self.hybrid is not None and self.settings.enable_hybrid_retrieval:
            try:
                pages = self.hybrid.hybrid_search(query, top_k=top_k * 2)
            except Exception:
                pages = []
            page_results = []
            for page in pages:
                page_results.append(
                    MemoryRetrievalResult(
                        memory_id=page.page_id, memory_type="SEMANTIC_PAGE",
                        content=page.descriptor, source_refs=[page.document_id],
                        evidence_status="SOURCE_UNVERIFIED", validity={},
                        scope="project_shared", reason=page.reason,
                        ranking_signals=dict(page.signals), lifecycle_state="ACTIVE",
                        score=page.score,
                    )
                )
            lists.append(page_results)
        fused: dict[str, tuple[float, MemoryRetrievalResult]] = {}
        for results in lists:
            for rank, result in enumerate(results):
                if not self._visible({"lifecycle_state": result.lifecycle_state,
                                      "scope": result.scope}, None, None):
                    continue
                contribution = 1.0 / (60 + rank + 1)
                previous_score, best = fused.get(result.memory_id, (0.0, result))
                signals = dict(best.ranking_signals)
                entities = {t.lower() for t in _TOKEN_RE.findall(query)}
                overlaps = entities & {t.lower() for t in _TOKEN_RE.findall(result.content)}
                signals["entity"] = len(overlaps) / max(1, len(entities))
                signals["temporal"] = 1.0 if (
                    result.validity.get("valid_until") == ""
                    or result.validity.get("valid_until", "9999") >= "2026"
                ) else 0.5
                if self.page_graph is not None:
                    try:
                        neighbors = self.page_graph.get_page_neighbors(result.memory_id)
                        signals["graph"] = 1.0 if neighbors else 0.0
                    except Exception:
                        signals["graph"] = 0.0
                result.ranking_signals = signals
                fused[result.memory_id] = (previous_score + contribution, result)
        ranked = sorted(fused.values(), key=lambda item: (-item[0], item[1].memory_id))
        return [result.to_dict() for _, result in ranked[:top_k]]
