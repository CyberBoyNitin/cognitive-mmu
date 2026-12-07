"""Semantic page data model and text normalization helpers."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from ..core.tokenizer import Tokenizer

PAGE_ID_RE = re.compile(r"^PAGE_\d{6,}$")
VA_RE = re.compile(r"^VA_\d{6,}$")

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "for", "from", "in",
    "into", "is", "it", "its", "of", "on", "or", "that", "the", "their", "this",
    "to", "was", "were", "with", "will", "you", "your", "we", "our", "if", "then",
    "return", "self", "true", "false", "null", "none", "import", "from",
}
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]*|\d+")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def normalize_text(text: str) -> str:
    """Normalize line endings and whitespace without destroying code structure."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    lines = [line.rstrip() for line in text.split("\n")]
    cleaned: list[str] = []
    blanks = 0
    for line in lines:
        if not line.strip():
            blanks += 1
            if blanks <= 2:
                cleaned.append("")
        else:
            blanks = 0
            cleaned.append(line)
    # Drop leading/trailing blank lines, keep internal structure intact.
    while cleaned and not cleaned[0]:
        cleaned.pop(0)
    while cleaned and not cleaned[-1]:
        cleaned.pop()
    return "\n".join(cleaned)


def make_descriptor(text: str, tokenizer: Tokenizer | None = None, max_tokens: int = 12) -> str:
    """Build a compact, deterministic descriptor (target: 8-12 tokens).

    The descriptor is an *index*, not a replacement for the page content.
    """
    head = "\n".join([ln for ln in text.split("\n")[:6] if ln.strip()]) or text
    tokens = _IDENT_RE.findall(head)
    counts: dict[str, int] = {}
    first_seen: dict[str, int] = {}
    for index, token in enumerate(tokens):
        low = token.lower()
        if low in _STOPWORDS or len(low) < 2:
            continue
        counts[low] = counts.get(low, 0) + 1
        first_seen.setdefault(low, index)
    ranked = sorted(counts, key=lambda w: (-counts[w], first_seen[w], w))
    words = ranked[:max_tokens]
    if len(words) < 4:
        for token in tokens:
            if token.lower() not in words and token.lower() not in _STOPWORDS:
                words.append(token.lower())
            if len(words) >= 6:
                break
    descriptor = " ".join(words) if words else "semantic page content"
    if tokenizer is not None:
        descriptor = tokenizer.truncate(descriptor, max_tokens)
    return descriptor


@dataclass
class Page:
    page_id: str
    virtual_address: str
    document_id: str
    page_index: int
    raw_text: str
    descriptor: str
    token_count: int
    embedding: list[float] | None = None
    created_at: str = field(default_factory=utc_now)
    last_accessed: str = field(default_factory=utc_now)
    access_count: int = 0
    is_pinned: bool = False
    is_dirty: bool = False
    version: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)
    residency: str = "L3"  # runtime state (L1 / L2 / L3), not persisted as truth

    def summary(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "virtual_address": self.virtual_address,
            "document_id": self.document_id,
            "page_index": self.page_index,
            "descriptor": self.descriptor,
            "token_count": self.token_count,
            "access_count": self.access_count,
            "last_accessed": self.last_accessed,
            "is_pinned": self.is_pinned,
            "is_dirty": self.is_dirty,
            "version": self.version,
            "residency": self.residency,
        }

    def to_dict(self) -> dict[str, Any]:
        data = self.summary()
        data.update({"raw_text": self.raw_text, "metadata": dict(self.metadata)})
        return data

    def to_row(self) -> tuple:
        import json

        return (
            self.page_id,
            self.virtual_address,
            self.document_id,
            self.page_index,
            self.raw_text,
            self.descriptor,
            self.token_count,
            json.dumps(self.embedding) if self.embedding is not None else None,
            self.created_at,
            self.last_accessed,
            self.access_count,
            int(self.is_pinned),
            int(self.is_dirty),
            self.version,
            json.dumps(self.metadata, ensure_ascii=False),
        )

    @classmethod
    def from_row(cls, row: Sequence[Any]) -> "Page":
        import json

        (
            page_id, virtual_address, document_id, page_index, raw_text, descriptor,
            token_count, embedding, created_at, last_accessed, access_count,
            is_pinned, is_dirty, version, metadata,
        ) = row
        return cls(
            page_id=page_id,
            virtual_address=virtual_address,
            document_id=document_id,
            page_index=page_index,
            raw_text=raw_text,
            descriptor=descriptor,
            token_count=token_count,
            embedding=json.loads(embedding) if embedding else None,
            created_at=created_at,
            last_accessed=last_accessed,
            access_count=access_count,
            is_pinned=bool(is_pinned),
            is_dirty=bool(is_dirty),
            version=version,
            metadata=json.loads(metadata) if metadata else {},
        )


PAGE_COLUMNS = (
    "page_id", "virtual_address", "document_id", "page_index", "raw_text",
    "descriptor", "token_count", "embedding", "created_at", "last_accessed",
    "access_count", "is_pinned", "is_dirty", "version", "metadata",
)


def page_from_mapping(row: Mapping[str, Any]) -> Page:
    """Build a Page from a sqlite Row-like mapping."""
    import json

    data = dict(row)
    if data.get("embedding"):
        data["embedding"] = json.loads(data["embedding"])
    else:
        data["embedding"] = None
    if data.get("metadata"):
        data["metadata"] = json.loads(data["metadata"])
    else:
        data["metadata"] = {}
    data["is_pinned"] = bool(data.get("is_pinned"))
    data["is_dirty"] = bool(data.get("is_dirty"))
    return Page(**{k: data[k] for k in Page.__dataclass_fields__ if k in data})
