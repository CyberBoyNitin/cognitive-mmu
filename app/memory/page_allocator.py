"""Document ingestion and semantic page allocation.

Pages are packed at line granularity (then word, then character granularity for
pathological single lines) so code and document structure survive normalization.
Each page receives a stable id and virtual address at ingest time.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from ..core.exceptions import DocumentIngestError
from ..core.tokenizer import Tokenizer
from .page import Page, make_descriptor, normalize_text, utc_now
from .page_store import PageStore
from .page_table import SemanticPageTable

_SUPPORTED_SUFFIXES = {
    ".txt", ".md", ".markdown", ".rst", ".py", ".js", ".jsx", ".ts", ".tsx",
    ".json", ".jsonl", ".yaml", ".yml", ".toml", ".csv", ".html", ".css",
    ".sql", ".sh", ".java", ".go", ".rs", ".c", ".cpp", ".h", ".log",
}
_SEGMENT_RE = re.compile(r"[^\n]*\n|[^\n]+")
_PIECE_RE = re.compile(r"\S+\s*|\s+")

EmbeddingFn = Callable[[list[str]], list[list[float]]]


@dataclass
class IngestResult:
    document_id: str
    source_name: str
    content_hash: str
    total_tokens: int
    pages: list[Page]

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "source_name": self.source_name,
            "content_hash": self.content_hash,
            "total_tokens": self.total_tokens,
            "page_count": len(self.pages),
            "page_ids": [p.page_id for p in self.pages],
        }


class PageAllocator:
    """Splits documents into persistent, addressable semantic pages."""

    def __init__(
        self,
        store: PageStore,
        page_table: SemanticPageTable,
        tokenizer: Tokenizer,
        page_size: int = 512,
        descriptor_tokens: int = 12,
        embed_fn: EmbeddingFn | None = None,
    ) -> None:
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        self.store = store
        self.page_table = page_table
        self.tokenizer = tokenizer
        self.page_size = page_size
        self.descriptor_tokens = descriptor_tokens
        self.embed_fn = embed_fn

    def pack(self, text: str, max_tokens: int | None = None) -> list[str]:
        """Greedily pack normalized text into chunks of at most ``max_tokens``."""
        budget = max_tokens or self.page_size
        chunks: list[str] = []
        current: list[str] = []
        used = 0

        def flush() -> None:
            nonlocal current, used
            if current:
                chunks.append("".join(current))
                current = []
                used = 0

        def add(piece: str, cost: int) -> None:
            nonlocal used
            if used + cost > budget and current:
                flush()
            current.append(piece)
            used += cost

        for segment in _SEGMENT_RE.findall(text):
            cost = self.tokenizer.count(segment)
            if cost <= budget:
                add(segment, cost)
                continue
            # Long line: split on whitespace while preserving separators.
            for piece in _PIECE_RE.findall(segment):
                piece_cost = self.tokenizer.count(piece)
                if piece_cost <= budget:
                    add(piece, piece_cost)
                    continue
                # Single pathological token (e.g. minified payload): char chunks.
                step = max(1, budget // 2)
                for start in range(0, len(piece), step):
                    sub = piece[start : start + step]
                    add(sub, self.tokenizer.count(sub))
        flush()
        return chunks

    def ingest_text(
        self,
        text: str,
        source_name: str = "inline",
        document_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> IngestResult:
        normalized = normalize_text(text)
        if not normalized.strip():
            raise DocumentIngestError(f"Document {source_name!r} has no usable text")
        chunks = self.pack(normalized)
        if not chunks:
            raise DocumentIngestError(f"Document {source_name!r} produced no pages")

        embeddings: list[list[float]] | None = None
        if self.embed_fn is not None:
            try:
                embeddings = self.embed_fn(chunks)
            except Exception:
                # Embeddings are an optimization; ingestion must still succeed.
                embeddings = None

        doc_seq = self.store.next_sequence("document")
        doc_id = document_id or f"DOC_{doc_seq:06d}"
        content_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        now = utc_now()
        pages: list[Page] = []
        for index, chunk in enumerate(chunks):
            seq = self.store.next_sequence("page")
            page = Page(
                page_id=f"PAGE_{seq:06d}",
                virtual_address=f"VA_{seq:06d}",
                document_id=doc_id,
                page_index=index,
                raw_text=chunk,
                descriptor=make_descriptor(chunk, self.tokenizer, self.descriptor_tokens),
                token_count=self.tokenizer.count(chunk),
                embedding=embeddings[index] if embeddings is not None else None,
                created_at=now,
                last_accessed=now,
                metadata={"source_name": source_name, "content_hash": content_hash},
            )
            pages.append(page)

        self.store.save_pages(pages)
        self.store.save_document(
            document_id=doc_id,
            source_name=source_name,
            content_hash=content_hash,
            total_tokens=sum(p.token_count for p in pages),
            page_count=len(pages),
            metadata={**(metadata or {}), "source_name": source_name},
            created_at=now,
        )
        for page in pages:
            self.page_table.register_page(page)
        return IngestResult(
            document_id=doc_id,
            source_name=source_name,
            content_hash=content_hash,
            total_tokens=sum(p.token_count for p in pages),
            pages=pages,
        )

    def ingest_file(self, path: Path | str, metadata: dict[str, Any] | None = None) -> IngestResult:
        file_path = Path(path).expanduser().resolve()
        if not file_path.is_file():
            raise DocumentIngestError(f"Not a file: {file_path}")
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            text = self._read_pdf(file_path)
        elif suffix in _SUPPORTED_SUFFIXES or suffix == "":
            try:
                text = file_path.read_text(encoding="utf-8")
            except UnicodeDecodeError as exc:
                raise DocumentIngestError(
                    f"File {file_path.name} is not UTF-8 text"
                ) from exc
        else:
            raise DocumentIngestError(f"Unsupported file type: {suffix or '(none)'}")
        return self.ingest_text(text, source_name=file_path.name, metadata=metadata)

    @staticmethod
    def _read_pdf(path: Path) -> str:
        """Optional PDF extraction; never required for v0.1."""
        try:
            from pypdf import PdfReader  # type: ignore
        except ImportError as exc:
            raise DocumentIngestError(
                "PDF ingestion requires the optional 'pypdf' package"
            ) from exc
        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
