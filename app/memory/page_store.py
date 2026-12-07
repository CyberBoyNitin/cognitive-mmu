"""SQLite-backed L3 storage. Original document text is never mutated by eviction."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable

from .page import Page, page_from_mapping

_DOCUMENT_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    document_id   TEXT PRIMARY KEY,
    source_name   TEXT NOT NULL,
    content_hash  TEXT NOT NULL,
    total_tokens  INTEGER NOT NULL,
    page_count    INTEGER NOT NULL,
    metadata      TEXT NOT NULL DEFAULT '{}',
    created_at    TEXT NOT NULL
);
"""
_PAGE_SCHEMA = """
CREATE TABLE IF NOT EXISTS pages (
    page_id          TEXT PRIMARY KEY,
    virtual_address  TEXT NOT NULL UNIQUE,
    document_id      TEXT NOT NULL,
    page_index       INTEGER NOT NULL,
    raw_text         TEXT NOT NULL,
    descriptor       TEXT NOT NULL,
    token_count      INTEGER NOT NULL,
    embedding        TEXT,
    created_at       TEXT NOT NULL,
    last_accessed    TEXT NOT NULL,
    access_count     INTEGER NOT NULL DEFAULT 0,
    is_pinned        INTEGER NOT NULL DEFAULT 0,
    is_dirty         INTEGER NOT NULL DEFAULT 0,
    version          INTEGER NOT NULL DEFAULT 1,
    metadata         TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_pages_document ON pages(document_id, page_index);
CREATE INDEX IF NOT EXISTS idx_pages_va ON pages(virtual_address);
"""
_EXTRA_SCHEMA = """
CREATE TABLE IF NOT EXISTS sequences (
    name  TEXT PRIMARY KEY,
    value INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS derived_memories (
    id              TEXT PRIMARY KEY,
    source_page_ids TEXT NOT NULL,
    content         TEXT NOT NULL,
    status          TEXT NOT NULL,
    version         INTEGER NOT NULL,
    created_at      TEXT NOT NULL,
    metadata        TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS page_history (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    page_id    TEXT NOT NULL,
    version    INTEGER NOT NULL,
    descriptor TEXT NOT NULL,
    note       TEXT NOT NULL,
    changed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    payload    TEXT NOT NULL,
    timestamp  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);
"""


class PageStore:
    """Thin, thread-safe SQLite persistence layer."""

    def __init__(self, db_path: Path | str) -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_DOCUMENT_SCHEMA + _PAGE_SCHEMA + _EXTRA_SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def next_sequence(self, name: str) -> int:
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO sequences(name, value) VALUES (?, 0)", (name,)
            )
            self._conn.execute(
                "UPDATE sequences SET value = value + 1 WHERE name = ?", (name,)
            )
            value = self._conn.execute(
                "SELECT value FROM sequences WHERE name = ?", (name,)
            ).fetchone()[0]
            self._conn.commit()
            return int(value)

    # -- documents ---------------------------------------------------------
    def save_document(
        self,
        document_id: str,
        source_name: str,
        content_hash: str,
        total_tokens: int,
        page_count: int,
        metadata: dict[str, Any] | None = None,
        created_at: str = "",
    ) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO documents
                   (document_id, source_name, content_hash, total_tokens,
                    page_count, metadata, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(document_id) DO UPDATE SET
                     source_name=excluded.source_name,
                     content_hash=excluded.content_hash,
                     total_tokens=excluded.total_tokens,
                     page_count=excluded.page_count,
                     metadata=excluded.metadata""",
                (
                    document_id, source_name, content_hash, total_tokens, page_count,
                    json.dumps(metadata or {}, ensure_ascii=False), created_at,
                ),
            )
            self._conn.commit()

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()
        return self._document_dict(row) if row else None

    def list_documents(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM documents ORDER BY created_at, document_id"
            ).fetchall()
        return [self._document_dict(r) for r in rows]

    @staticmethod
    def _document_dict(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data["metadata"] = json.loads(data.get("metadata") or "{}")
        return data

    # -- pages -------------------------------------------------------------
    def save_pages(self, pages: Iterable[Page]) -> None:
        with self._lock:
            self._conn.executemany(
                """INSERT INTO pages
                   (page_id, virtual_address, document_id, page_index, raw_text,
                    descriptor, token_count, embedding, created_at, last_accessed,
                    access_count, is_pinned, is_dirty, version, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(page_id) DO UPDATE SET
                     descriptor=excluded.descriptor,
                     token_count=excluded.token_count,
                     embedding=excluded.embedding,
                     last_accessed=excluded.last_accessed,
                     access_count=excluded.access_count,
                     is_pinned=excluded.is_pinned,
                     is_dirty=excluded.is_dirty,
                     version=excluded.version,
                     metadata=excluded.metadata""",
                [p.to_row() for p in pages],
            )
            self._conn.commit()

    def save_page(self, page: Page) -> None:
        self.save_pages([page])

    def get_page(self, page_id: str) -> Page | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM pages WHERE page_id = ?", (page_id,)
            ).fetchone()
        return page_from_mapping(row) if row else None

    def get_page_by_address(self, virtual_address: str) -> Page | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM pages WHERE virtual_address = ?", (virtual_address,)
            ).fetchone()
        return page_from_mapping(row) if row else None

    def list_pages(
        self, document_id: str | None = None, limit: int | None = None, offset: int = 0
    ) -> list[Page]:
        query = "SELECT * FROM pages"
        params: list[Any] = []
        if document_id is not None:
            query += " WHERE document_id = ?"
            params.append(document_id)
        query += " ORDER BY page_id"
        if limit is not None:
            query += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [page_from_mapping(r) for r in rows]

    def update_page(self, page_id: str, **fields: Any) -> None:
        allowed = {
            "descriptor", "last_accessed", "access_count", "is_pinned", "is_dirty",
            "version", "metadata", "embedding",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return
        if "metadata" in updates:
            updates["metadata"] = json.dumps(updates["metadata"], ensure_ascii=False)
        if "embedding" in updates and updates["embedding"] is not None:
            updates["embedding"] = json.dumps(updates["embedding"])
        if "is_pinned" in updates:
            updates["is_pinned"] = int(bool(updates["is_pinned"]))
        if "is_dirty" in updates:
            updates["is_dirty"] = int(bool(updates["is_dirty"]))
        assignments = ", ".join(f"{k} = ?" for k in updates)
        with self._lock:
            self._conn.execute(
                f"UPDATE pages SET {assignments} WHERE page_id = ?",
                [*updates.values(), page_id],
            )
            self._conn.commit()

    def delete_page(self, page_id: str) -> None:
        """Explicit administrative deletion only. Eviction never calls this."""
        with self._lock:
            self._conn.execute("DELETE FROM pages WHERE page_id = ?", (page_id,))
            self._conn.commit()

    def stats(self) -> dict[str, int]:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS pages, COALESCE(SUM(token_count), 0) AS tokens "
                "FROM pages"
            ).fetchone()
            docs = self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        return {
            "total_pages": int(row["pages"]),
            "total_source_tokens": int(row["tokens"]),
            "total_documents": int(docs),
        }

    # -- derived memory / history / events ---------------------------------
    def add_derived_memory(
        self,
        record_id: str,
        source_page_ids: list[str],
        content: str,
        status: str,
        version: int,
        created_at: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO derived_memories
                   (id, source_page_ids, content, status, version, created_at, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    record_id, json.dumps(source_page_ids), content, status, version,
                    created_at, json.dumps(metadata or {}, ensure_ascii=False),
                ),
            )
            self._conn.commit()

    def list_derived_memories(self, page_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM derived_memories ORDER BY created_at, id"
            ).fetchall()
        results = []
        for row in rows:
            data = dict(row)
            data["source_page_ids"] = json.loads(data["source_page_ids"])
            data["metadata"] = json.loads(data["metadata"] or "{}")
            if page_id is None or page_id in data["source_page_ids"]:
                results.append(data)
        return results

    def add_page_history(
        self, page_id: str, version: int, descriptor: str, note: str, changed_at: str
    ) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO page_history(page_id, version, descriptor, note, changed_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (page_id, version, descriptor, note, changed_at),
            )
            self._conn.commit()

    def list_page_history(self, page_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM page_history WHERE page_id = ? ORDER BY id", (page_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def add_event(self, event_type: str, payload: dict[str, Any], timestamp: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO events(event_type, payload, timestamp) VALUES (?, ?, ?)",
                (event_type, json.dumps(payload, ensure_ascii=False, default=str), timestamp),
            )
            self._conn.commit()

    def list_events(
        self, event_type: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        with self._lock:
            if event_type:
                rows = self._conn.execute(
                    "SELECT * FROM events WHERE event_type = ? "
                    "ORDER BY id DESC LIMIT ?", (event_type, limit)
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
        results = []
        for row in rows:
            data = dict(row)
            data["payload"] = json.loads(data["payload"])
            results.append(data)
        return results
