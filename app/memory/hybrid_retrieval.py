"""Hybrid retrieval v0.2: RRF fusion, metadata filters and graph expansion."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from ..core.config import Settings
from .page import Page
from .page_table import SemanticPageTable
from .retrieval import RetrievalEngine

_RRF_K = 60
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]*|\d+")
_STOPWORDS = {"the", "and", "for", "from", "with", "that", "this", "into", "what", "why"}


@dataclass
class HybridCandidate:
    page_id: str
    descriptor: str
    score: float
    method: str
    residency: str
    document_id: str = ""
    reason: str = ""
    signals: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "descriptor": self.descriptor,
            "score": round(self.score, 6),
            "method": self.method,
            "residency": self.residency,
            "document_id": self.document_id,
            "reason": self.reason,
            "signals": {k: round(v, 6) for k, v in self.signals.items()},
        }


class CrossEncoderReranker:
    """Optional cross-encoder interface; never required for normal operation."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None
        self._error: str | None = None

    @property
    def available(self) -> bool:
        if self._model is not None:
            return True
        if self._error is not None:
            return False
        try:
            from sentence_transformers import CrossEncoder  # type: ignore

            self._model = CrossEncoder(self.model_name)
            return True
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            return False

    def rerank(self, query: str, candidates: list[HybridCandidate]) -> list[HybridCandidate]:
        if not self.available or self._model is None:
            return candidates
        try:
            pairs = [(query, c.descriptor) for c in candidates]
            values = self._model.predict(pairs)
            for candidate, value in zip(candidates, values):
                candidate.signals["cross_encoder"] = float(value)
            return sorted(
                candidates,
                key=lambda c: (-c.signals.get("cross_encoder", 0.0), c.page_id),
            )
        except Exception:
            return candidates

    def info(self) -> dict[str, Any]:
        return {"available": self.available, "model": self.model_name, "error": self._error}


class HybridRetrievalV2:
    """Provenance-aware retrieval that preserves v0.1 RetrievalEngine."""

    def __init__(
        self,
        retrieval: RetrievalEngine,
        settings: Settings | None = None,
        page_graph: Any = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.retrieval = retrieval
        self.store = retrieval.store
        self.page_table: SemanticPageTable = retrieval.page_table
        self.settings = settings or Settings()
        self.page_graph = page_graph
        self.reranker = reranker or CrossEncoderReranker()
        self.calls = 0
        self.last_latency_ms = 0.0
        self.total_latency_ms = 0.0

    @staticmethod
    def normalize_query(query: str) -> str:
        terms = [t for t in _TOKEN_RE.findall(query.lower()) if len(t) > 1]
        return " ".join(t for t in terms if t not in _STOPWORDS)

    def _passes_filters(self, page: Page, filters: dict[str, Any] | None) -> bool:
        if not filters:
            return True
        if filters.get("document_id") and page.document_id != filters["document_id"]:
            return False
        role = filters.get("role")
        if role and str(page.metadata.get("role", "")) != str(role):
            return False
        return True

    def _make_candidate(self, page_id: str, score: float, method: str, reason: str) -> HybridCandidate | None:
        page = self.store.get_page(page_id)
        if page is None:
            return None
        return HybridCandidate(
            page_id=page_id,
            descriptor=page.descriptor,
            score=score,
            method=method,
            residency=self.page_table.get_residency(page_id) or "L3",
            document_id=page.document_id,
            reason=reason,
            signals={method: score},
        )

    def hybrid_search(
        self,
        query: str,
        top_k: int = 8,
        filters: dict[str, Any] | None = None,
        use_graph: bool = True,
        subgoal: str = "",
        rerank: bool = False,
    ) -> list[HybridCandidate]:
        import time

        start = time.perf_counter()
        self.calls += 1
        normalized = self.normalize_query(query)
        pool = max(top_k * 3, 10)
        ranked_lists: list[tuple[str, list[tuple[str, float]]]] = []

        lexical = self.retrieval.search_pages(normalized or query, top_k=pool)
        ranked_lists.append(
            ("bm25", [(r.page_id, float(r.score)) for r in lexical])
        )
        if self.settings.enable_hybrid_retrieval:
            descriptor_hits = self.retrieval.search_by_descriptor(normalized or query, top_k=pool)
            ranked_lists.append(
                ("descriptor", [(r.page_id, float(r.score)) for r in descriptor_hits])
            )

        seeds = [r.page_id for r in lexical[:3]]
        if use_graph and self.settings.enable_page_graph and self.page_graph is not None:
            graph_hits: list[tuple[str, float]] = []
            for seed in seeds:
                for edge in self.page_graph.get_related_pages(seed, min_score=0.1):
                    if edge.target_page_id in seeds:
                        continue
                    graph_hits.append((edge.target_page_id, edge.score))
            if graph_hits:
                ranked_lists.append(("graph", graph_hits))

        fused: dict[str, float] = {}
        reasons: dict[str, list[str]] = {}
        signals: dict[str, dict[str, float]] = {}
        for method, ranked in ranked_lists:
            seen: set[str] = set()
            for rank, (page_id, raw_score) in enumerate(ranked):
                if page_id in seen:
                    continue
                seen.add(page_id)
                contribution = 1.0 / (_RRF_K + rank + 1)
                fused[page_id] = fused.get(page_id, 0.0) + contribution
                reasons.setdefault(page_id, []).append(f"{method}#{rank + 1}")
                signals.setdefault(page_id, {})[method] = float(raw_score)

        candidates: list[HybridCandidate] = []
        for page_id, score in sorted(fused.items(), key=lambda item: (-item[1], item[0])):
            page = self.store.get_page(page_id)
            if page is None or not self._passes_filters(page, filters):
                continue
            candidate = self._make_candidate(page_id, score, "rrf_hybrid", ", ".join(reasons[page_id]))
            if candidate:
                candidate.signals.update(signals[page_id])
                candidate.reason = "RRF fused: " + candidate.reason
                if subgoal:
                    candidate.reason += f" | subgoal={subgoal}"
                candidates.append(candidate)
            if len(candidates) >= top_k:
                break
        if rerank or (self.settings.enable_cross_encoder and candidates):
            candidates = self.rerank_candidates(query, candidates)
        self.last_latency_ms = (time.perf_counter() - start) * 1000.0
        self.total_latency_ms += self.last_latency_ms
        return candidates

    def retrieve_by_subgoal(self, subgoal: Any, top_k: int = 8) -> list[HybridCandidate]:
        text = subgoal.text if hasattr(subgoal, "text") else str(subgoal)
        keywords = getattr(subgoal, "keywords", []) or []
        query = " ".join(keywords) or text
        return self.hybrid_search(query, top_k=top_k, subgoal=text)

    def retrieve_with_graph_expansion(
        self, query: str, seed_page_ids: Iterable[str], top_k: int = 8
    ) -> list[HybridCandidate]:
        if not self.settings.enable_page_graph or self.page_graph is None:
            return self.hybrid_search(query, top_k=top_k, use_graph=False)
        expanded: list[tuple[str, float]] = []
        for seed_id in seed_page_ids:
            for edge in self.page_graph.get_related_pages(seed_id, min_score=0.1):
                expanded.append((edge.target_page_id, edge.score))
        results = self.hybrid_search(query, top_k=top_k, use_graph=True)
        known = {r.page_id for r in results}
        for page_id, score in sorted(expanded, key=lambda item: (-item[1], item[0])):
            if page_id in known:
                continue
            candidate = self._make_candidate(page_id, score, "graph_expansion", "page graph neighbor")
            if candidate:
                results.append(candidate)
                known.add(page_id)
            if len(results) >= top_k:
                break
        return results[:top_k]

    def rerank_candidates(
        self, query: str, candidates: list[HybridCandidate]
    ) -> list[HybridCandidate]:
        reranked = self.reranker.rerank(query, candidates)
        for candidate in reranked:
            candidate.signals["reranked"] = 1.0
        return reranked

    def info(self) -> dict[str, Any]:
        return {
            "enabled": self.settings.enable_hybrid_retrieval,
            "method": "rrf_hybrid",
            "reranker": self.reranker.info(),
            "calls": self.calls,
            "last_latency_ms": round(self.last_latency_ms, 3),
        }
