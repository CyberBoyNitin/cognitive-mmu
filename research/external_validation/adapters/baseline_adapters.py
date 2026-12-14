"""Comparable retrieval baselines under identical inputs and budgets."""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from cognitive_mmu import CognitiveRuntimeSync
from app.core.tokenizer import Tokenizer

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*|\d+")


def context_tokens(results: list[dict[str, Any]], tokenizer: Tokenizer) -> int:
    return tokenizer.count("\n".join(str(r.get("text", "")) for r in results))


class Baseline:
    name = "base"

    def fit(self, facts: list[dict[str, Any]]) -> "Baseline":
        self.facts = list(facts)
        return self

    def retrieve(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        raise NotImplementedError


class FullContextBaseline(Baseline):
    name = "full_context"

    def retrieve(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        return [
            {"id": f["id"], "text": f["text"], "score": 1.0, "source": "full_context"}
            for f in self.facts[:k]
        ]


class SummaryBaseline(Baseline):
    name = "conversation_summary"

    def retrieve(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        summary = " ".join(f["text"] for f in self.facts[: max(1, k)])
        return [
            {
                "id": "SUMMARY",
                "text": summary[:1200],
                "score": 1.0,
                "source": "summary",
            }
        ]


class LexicalBaseline(Baseline):
    """Local BM25-like lexical top-K; dense RAG is not available here."""
    name = "lexical_top_k"

    def retrieve(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        terms = {t.lower() for t in _TOKEN_RE.findall(query)}
        scored = []
        for fact in self.facts:
            text = fact["text"].lower()
            score = sum(1 for term in terms if term in text)
            if score:
                scored.append(
                    {"id": fact["id"], "text": fact["text"], "score": float(score),
                     "source": "lexical"}
                )
        scored.sort(key=lambda r: (-r["score"], r["id"]))
        return scored[:k]


class HybridBaseline(Baseline):
    name = "hybrid_lexical_entity"

    def retrieve(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        entities = {t for t in re.findall(r"\b[A-Z][A-Za-z0-9_-]{2,}\b", query)}
        results = LexicalBaseline().fit(self.facts).retrieve(query, k)
        for result in results:
            boost = sum(1 for e in entities if e in result["text"])
            result["score"] += boost * 0.25
            result["source"] = "hybrid"
        results.sort(key=lambda r: (-r["score"], r["id"]))
        return results[:k]


class CMMUBaseline(Baseline):
    name = "cognitive_mmu"

    def __init__(self, mode: str = "deterministic", root: Path | None = None) -> None:
        self.mode = mode
        self.name = f"cognitive_mmu_{mode}"
        self.root = root or Path("data/external_validation_runtime.db")
        self.runtime: CognitiveRuntimeSync | None = None
        self.id_map: dict[str, str] = {}

    def fit(self, facts: list[dict[str, Any]]) -> "CMMUBaseline":
        config: dict[str, Any] = {
            "db_path": str(self.root),
            "prefetch_mode": "disabled" if self.mode == "deterministic" else "conservative",
        }
        self.runtime = CognitiveRuntimeSync(config)
        self.runtime.initialize()
        for fact in facts:
            stored = self.runtime.store(
                fact["text"], namespace=fact.get("namespace", "default"),
                descriptor=fact.get("descriptor", fact["text"][:80]),
                source_id=fact.get("source_id", ""),
            )
            self.id_map[stored["memory_id"]] = fact["id"]
        return self

    def retrieve(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        assert self.runtime is not None
        results = self.runtime.retrieve(query, top_k=k)
        return [
            {"id": self.id_map.get(r["memory_id"], r["memory_id"]),
             "text": r["content_reference"],
             "score": 0.9, "source": self.name}
            for r in results[:k]
        ]

    def close(self) -> None:
        if self.runtime is not None:
            self.runtime.shutdown()


def make_baseline(name: str, root: Path) -> Baseline:
    if name == "full_context":
        return FullContextBaseline()
    if name == "conversation_summary":
        return SummaryBaseline()
    if name == "lexical_top_k":
        return LexicalBaseline()
    if name == "hybrid":
        return HybridBaseline()
    if name.startswith("cognitive_mmu"):
        return CMMUBaseline(name.split("_")[-1], root)
    raise ValueError(f"Unknown baseline: {name}")
