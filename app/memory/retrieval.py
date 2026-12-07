"""Lexical (BM25) and optional dense retrieval over semantic pages."""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Any

from ..core.exceptions import EmbeddingUnavailable
from .page import Page
from .page_store import PageStore
from .page_table import SemanticPageTable

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]*|\d+")


@dataclass
class RetrievalResult:
    page_id: str
    descriptor: str
    score: float
    method: str
    residency: str
    document_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "descriptor": self.descriptor,
            "score": round(self.score, 6),
            "method": self.method,
            "residency": self.residency,
            "document_id": self.document_id,
        }


def lexical_tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text) if len(t) > 1]


class BM25Index:
    """Self-contained BM25 implementation (no external search dependency)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: dict[str, list[str]] = {}
        self._lengths: dict[str, int] = {}
        self._avgdl = 0.0
        self._df: dict[str, int] = {}
        self._n = 0

    def build(self, pages: list[Page]) -> None:
        self._docs = {}
        self._df = {}
        for page in pages:
            tokens = lexical_tokens(page.descriptor + " " + page.raw_text)
            self._docs[page.page_id] = tokens
            for term in set(tokens):
                self._df[term] = self._df.get(term, 0) + 1
        self._lengths = {pid: len(toks) for pid, toks in self._docs.items()}
        self._n = len(self._docs)
        self._avgdl = sum(self._lengths.values()) / self._n if self._n else 0.0

    def score(self, query: str, page_id: str) -> float:
        tokens = self._docs.get(page_id, [])
        if not tokens or self._n == 0 or self._avgdl <= 0:
            return 0.0
        terms = lexical_tokens(query)
        dl = self._lengths[page_id]
        result = 0.0
        for term in terms:
            tf = tokens.count(term)
            if not tf:
                continue
            df = self._df.get(term, 0)
            idf = math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))
            denom = tf + self.k1 * (1 - self.b + self.b * dl / self._avgdl)
            result += idf * (tf * (self.k1 + 1)) / denom
        return result


class EmbeddingProvider:
    """Optional local dense embeddings with graceful degradation."""

    def __init__(self, model_name: str) -> None:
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
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._model = SentenceTransformer(self.model_name)
            return True
        except Exception as exc:  # missing dependency, model download, etc.
            self._error = f"{type(exc).__name__}: {exc}"
            return False

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not self.available or self._model is None:
            raise EmbeddingUnavailable(self._error or "sentence-transformers unavailable")
        vectors = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [list(map(float, vector)) for vector in vectors]

    def info(self) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "available": self.available,
            "error": self._error,
        }


class RetrievalEngine:
    """Unified retrieval facade. Results are descriptors, never page content."""

    def __init__(
        self,
        store: PageStore,
        page_table: SemanticPageTable,
        embedding_enabled: bool = False,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.store = store
        self.page_table = page_table
        self.embedding_enabled = embedding_enabled
        self.provider = EmbeddingProvider(embedding_model) if embedding_enabled else None
        self._index = BM25Index()
        self._dirty = True
        self._pages: dict[str, Page] = {}
        self.last_latency_ms = 0.0
        self.search_count = 0

    def invalidate(self) -> None:
        self._dirty = True

    def _refresh(self) -> None:
        if not self._dirty:
            return
        pages = self.store.list_pages()
        self._pages = {p.page_id: p for p in pages}
        self._index.build(pages)
        self._dirty = False

    def _dense_scores(self, query: str, page_ids: list[str]) -> dict[str, float] | None:
        if self.provider is None or not self.provider.available:
            return None
        try:
            q_vector = self.provider.embed([query])[0]
        except Exception:
            return None
        scored: dict[str, float] = {}
        for pid in page_ids:
            page = self._pages[pid]
            if page.embedding is None:
                continue
            dot = sum(a * b for a, b in zip(q_vector, page.embedding))
            scored[pid] = dot
        return scored or None

    def search_pages(self, query: str, top_k: int = 8) -> list[RetrievalResult]:
        start = time.perf_counter()
        self.search_count += 1
        self._refresh()
        page_ids = list(self._pages)
        method = "lexical_bm25"
        scores: dict[str, float] = {
            pid: self._index.score(query, pid) for pid in page_ids
        }
        dense = self._dense_scores(query, page_ids) if self.embedding_enabled else None
        if dense is not None:
            # Blend dense cosine with BM25 (both are relevance indicators, not content).
            for pid, value in dense.items():
                scores[pid] = 0.7 * value + 0.3 * scores[pid]
            method = "hybrid_bm25_dense"
        ranked = sorted(
            ((pid, score) for pid, score in scores.items() if score > 0),
            key=lambda item: (-item[1], item[0]),
        )[:top_k]
        results = [
            RetrievalResult(
                page_id=pid,
                descriptor=self._pages[pid].descriptor,
                score=score,
                method=method,
                residency=self.page_table.get_residency(pid) or "L3",
                document_id=self._pages[pid].document_id,
            )
            for pid, score in ranked
        ]
        self.last_latency_ms = (time.perf_counter() - start) * 1000.0
        return results

    def search_by_descriptor(self, query: str, top_k: int = 8) -> list[RetrievalResult]:
        self._refresh()
        ranked = self.page_table.search_descriptors(query, top_k=top_k)
        return [
            RetrievalResult(
                page_id=entry.page_id,
                descriptor=entry.descriptor,
                score=float(score),
                method="descriptor_lexical",
                residency=entry.residency,
                document_id=entry.document_id,
            )
            for entry, score in ranked
        ]

    def search_by_document(self, document_id: str) -> list[RetrievalResult]:
        self._refresh()
        return [
            RetrievalResult(
                page_id=page.page_id,
                descriptor=page.descriptor,
                score=0.0,
                method="document_scan",
                residency=self.page_table.get_residency(page.page_id) or "L3",
                document_id=document_id,
            )
            for page in self.store.list_pages(document_id=document_id)
        ]

    def retrieve_relevant_pages(self, query: str, top_k: int = 8) -> list[RetrievalResult]:
        return self.search_pages(query, top_k)

    def info(self) -> dict[str, Any]:
        return {
            "method": "hybrid_bm25_dense" if self.embedding_enabled else "lexical_bm25",
            "embeddings_enabled": self.embedding_enabled,
            "embedding": self.provider.info() if self.provider else None,
            "search_count": self.search_count,
            "last_latency_ms": round(self.last_latency_ms, 3),
        }
