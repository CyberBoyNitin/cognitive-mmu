"""SQLite-backed Semantic Page Graph.

Edges are evidence-bearing, not arbitrary associations. Relationships can come
from document structure, metadata, entity overlap, code references, observed
access history, or model suggestions (which stay unverified).
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable

from ..core.config import Settings
from .page import Page, utc_now
from .page_store import PageStore

RELATIONSHIP_TYPES = {
    "REFERENCES", "DEPENDS_ON", "SAME_DOCUMENT", "SAME_ENTITY",
    "RELATED_TOPIC", "CO_ACCESSED", "PRECEDES", "DERIVED_FROM",
}
_ENTITY_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_-]{2,}\b")
_ENTITY_STOPWORDS = {
    "the", "and", "for", "from", "this", "that", "with", "into", "section",
    "record", "module", "class", "def", "return", "import", " None", "true",
    "false", "self", "note", "notes", "data", "page", "reference",
}
_PAGE_REF_RE = re.compile(r"\b(PAGE_\d{6,})\b")


@dataclass
class PageRelationship:
    source_page_id: str
    target_page_id: str
    relation_type: str
    score: float
    evidence: str
    origin: str
    verified: bool
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_page_id": self.source_page_id,
            "target_page_id": self.target_page_id,
            "relation_type": self.relation_type,
            "score": round(self.score, 6),
            "evidence": self.evidence,
            "origin": self.origin,
            "verified": self.verified,
            "created_at": self.created_at,
        }


def _entities(text: str, limit: int = 10) -> list[str]:
    counts: dict[str, int] = defaultdict(int)
    for token in _ENTITY_RE.findall(text[:6000]):
        low = token.lower().strip()
        if low in _ENTITY_STOPWORDS or len(low) < 4:
            continue
        counts[low] += 1
    ranked = sorted(counts, key=lambda k: (-counts[k], k))
    return ranked[:limit]


class SemanticPageGraph:
    def __init__(self, store: PageStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.max_auto_edges = 400

    def add_relationship(
        self,
        source_page_id: str,
        target_page_id: str,
        relation_type: str,
        score: float,
        evidence: str = "",
        origin: str = "explicit_metadata",
        verified: bool = True,
    ) -> PageRelationship:
        if relation_type not in RELATIONSHIP_TYPES:
            raise ValueError(
                f"Invalid relationship type {relation_type!r}; "
                f"expected one of {sorted(RELATIONSHIP_TYPES)}"
            )
        if source_page_id == target_page_id:
            raise ValueError("Self-relationships are not allowed")
        if not 0.0 <= score <= 1.0:
            raise ValueError("Relationship score must be in [0, 1]")
        if self.store.get_page(source_page_id) is None:
            raise ValueError(f"Unknown source page: {source_page_id}")
        if self.store.get_page(target_page_id) is None:
            raise ValueError(f"Unknown target page: {target_page_id}")
        now = utc_now()
        self.store.add_relationship(
            source_page_id, target_page_id, relation_type, score,
            evidence, origin, verified, now,
        )
        return PageRelationship(
            source_page_id, target_page_id, relation_type, score,
            evidence, origin, verified, now,
        )

    def remove_relationship(
        self, source_page_id: str, target_page_id: str, relation_type: str | None = None
    ) -> int:
        return self.store.remove_relationship(source_page_id, target_page_id, relation_type)

    def get_related_pages(
        self,
        page_id: str,
        relation_type: str | None = None,
        min_score: float = 0.0,
        verified_only: bool = False,
        direction: str = "outgoing",
    ) -> list[PageRelationship]:
        outgoing = self.store.list_relationships(source_page_id=page_id, relation_type=relation_type)
        incoming = self.store.list_relationships(target_page_id=page_id, relation_type=relation_type)
        for rel in incoming:
            rel["source_page_id"], rel["target_page_id"] = (
                rel["target_page_id"], rel["source_page_id"]
            )
        if direction == "outgoing":
            rows = outgoing
        elif direction == "incoming":
            rows = incoming
        else:
            rows = outgoing + incoming
        results = [
            PageRelationship(
                source_page_id=r["source_page_id"], target_page_id=r["target_page_id"],
                relation_type=r["relation_type"], score=float(r["score"]),
                evidence=r["evidence"], origin=r["origin"], verified=bool(r["verified"]),
                created_at=r["created_at"],
            )
            for r in rows
            if float(r["score"]) >= min_score
            and (not verified_only or bool(r["verified"]))
        ]
        return sorted(results, key=lambda r: (-r.score, r.target_page_id))

    def get_page_neighbors(self, page_id: str, min_score: float = 0.0) -> list[str]:
        return list(dict.fromkeys(
            r.target_page_id for r in self.get_related_pages(page_id, min_score=min_score)
        ))

    def get_dependency_chain(
        self, page_id: str, max_depth: int = 8
    ) -> list[str]:
        """Follow DEPENDS_ON/PRECEDES edges; cycles terminate deterministically."""
        chain: list[str] = []
        visited = {page_id}
        current = page_id
        for _ in range(max_depth):
            edges = [
                r for r in self.get_related_pages(current, verified_only=False)
                if r.relation_type in {"DEPENDS_ON", "PRECEDES"}
                and r.target_page_id not in visited
            ]
            if not edges:
                break
            current = edges[0].target_page_id
            chain.append(current)
            visited.add(current)
        return chain

    def get_graph_statistics(self) -> dict[str, Any]:
        rows = self.store.list_relationships()
        by_type: dict[str, int] = defaultdict(int)
        by_origin: dict[str, int] = defaultdict(int)
        for row in rows:
            by_type[row["relation_type"]] += 1
            by_origin[row["origin"]] += 1
        nodes = {r["source_page_id"] for r in rows} | {r["target_page_id"] for r in rows}
        return {
            "nodes": len(nodes),
            "edges": len(rows),
            "by_type": dict(sorted(by_type.items())),
            "by_origin": dict(sorted(by_origin.items())),
            "unverified_edges": sum(1 for r in rows if not r["verified"]),
        }

    def build_from_pages(self, pages: Iterable[Page]) -> int:
        """Derive structural and entity edges at ingestion time."""
        pages = list(pages)
        if not self.settings.enable_page_graph:
            return 0
        added = 0
        entity_index: dict[str, list[str]] = defaultdict(list)
        for page in pages:
            for entity in _entities(page.raw_text + " " + page.descriptor):
                entity_index[entity].append(page.page_id)
            for target in _PAGE_REF_RE.findall(page.raw_text):
                if target != page.page_id and self.store.get_page(target):
                    try:
                        self.add_relationship(
                            page.page_id, target, "REFERENCES", 0.8,
                            evidence="explicit PAGE_ reference in page text",
                            origin="code_reference", verified=True,
                        )
                        added += 1
                    except ValueError:
                        pass
        by_document: dict[str, list[Page]] = defaultdict(list)
        for page in pages:
            by_document[page.document_id].append(page)
        for document_pages in by_document.values():
            document_pages.sort(key=lambda p: p.page_index)
            for earlier, later in zip(document_pages, document_pages[1:]):
                self.add_relationship(
                    earlier.page_id, later.page_id, "PRECEDES", 0.7,
                    evidence=f"adjacent pages in {earlier.document_id}",
                    origin="document_structure", verified=True,
                )
                self.add_relationship(
                    earlier.page_id, later.page_id, "SAME_DOCUMENT", 1.0,
                    evidence=f"both belong to {earlier.document_id}",
                    origin="document_structure", verified=True,
                )
                added += 2
        for entity, page_ids in entity_index.items():
            unique_ids = list(dict.fromkeys(page_ids))
            if len(unique_ids) < 2 or len(unique_ids) > 12:
                continue
            for i in range(len(unique_ids)):
                for j in range(i + 1, len(unique_ids)):
                    if added >= self.max_auto_edges:
                        return added
                    try:
                        self.add_relationship(
                            unique_ids[i], unique_ids[j], "SAME_ENTITY", 0.6,
                            evidence=f"shared entity: {entity}",
                            origin="entity_extraction", verified=False,
                        )
                        added += 1
                    except ValueError:
                        pass
        return added
