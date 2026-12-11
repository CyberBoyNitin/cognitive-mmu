"""SQLite-backed L3 storage. Original document text is never mutated by eviction."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable

from .page import Page, page_from_mapping, utc_now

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
_V2_SCHEMA = """
CREATE TABLE IF NOT EXISTS page_relationships (
    source_page_id TEXT NOT NULL,
    target_page_id TEXT NOT NULL,
    relation_type  TEXT NOT NULL,
    score          REAL NOT NULL,
    evidence       TEXT NOT NULL DEFAULT '',
    origin         TEXT NOT NULL,
    verified       INTEGER NOT NULL DEFAULT 0,
    created_at     TEXT NOT NULL,
    PRIMARY KEY (source_page_id, target_page_id, relation_type)
);
CREATE INDEX IF NOT EXISTS idx_relationships_target ON page_relationships(target_page_id);
CREATE TABLE IF NOT EXISTS access_history (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    task_id    TEXT NOT NULL,
    page_id    TEXT NOT NULL,
    event_type TEXT NOT NULL,
    timestamp  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_access_history_page ON access_history(page_id);
CREATE TABLE IF NOT EXISTS predictions (
    id         TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    task_id    TEXT NOT NULL,
    page_id    TEXT NOT NULL,
    score      REAL NOT NULL,
    confidence REAL NOT NULL,
    signals    TEXT NOT NULL,
    reason     TEXT NOT NULL,
    subgoal    TEXT NOT NULL DEFAULT '',
    outcome    TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS prefetch_outcomes (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT NOT NULL,
    task_id       TEXT NOT NULL,
    page_id       TEXT NOT NULL,
    status        TEXT NOT NULL,
    used          INTEGER NOT NULL DEFAULT 0,
    wasted        INTEGER NOT NULL DEFAULT 0,
    latency_ms    REAL NOT NULL DEFAULT 0,
    time_to_use_ms REAL NOT NULL DEFAULT 0,
    created_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS coaccess (
    page_a   TEXT NOT NULL,
    page_b   TEXT NOT NULL,
    count    INTEGER NOT NULL,
    last_seen TEXT NOT NULL,
    PRIMARY KEY (page_a, page_b)
);
CREATE TABLE IF NOT EXISTS page_evidence (
    page_id       TEXT PRIMARY KEY,
    document_id   TEXT NOT NULL,
    page_index    INTEGER NOT NULL,
    reason        TEXT NOT NULL,
    retrieved_at  TEXT NOT NULL,
    source_version INTEGER NOT NULL,
    session_id    TEXT NOT NULL,
    task_id       TEXT NOT NULL,
    prediction_id TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS learning_counters (
    name  TEXT PRIMARY KEY,
    value INTEGER NOT NULL DEFAULT 0
);
"""
_V10_SCHEMA = """
CREATE TABLE IF NOT EXISTS unified_memories (
    memory_id          TEXT PRIMARY KEY,
    namespace_id       TEXT NOT NULL DEFAULT 'default',
    owner_id           TEXT NOT NULL DEFAULT '',
    agent_id           TEXT NOT NULL DEFAULT '',
    task_id            TEXT NOT NULL DEFAULT '',
    content_reference  TEXT NOT NULL DEFAULT '',
    semantic_descriptor TEXT NOT NULL DEFAULT '',
    embedding_reference TEXT NOT NULL DEFAULT '',
    memory_type        TEXT NOT NULL DEFAULT 'SEMANTIC',
    source_id          TEXT NOT NULL DEFAULT '',
    provenance_json    TEXT NOT NULL DEFAULT '{}',
    creation_timestamp TEXT NOT NULL,
    update_timestamp   TEXT NOT NULL,
    last_accessed_timestamp TEXT NOT NULL DEFAULT '',
    version            INTEGER NOT NULL DEFAULT 1,
    confidence         REAL NOT NULL DEFAULT 0,
    verification_status TEXT NOT NULL DEFAULT 'UNVERIFIED',
    temporal_validity_json TEXT NOT NULL DEFAULT '{}',
    access_policy_json TEXT NOT NULL DEFAULT '{}',
    storage_location   TEXT NOT NULL DEFAULT '',
    integrity_metadata_json TEXT NOT NULL DEFAULT '{}',
    schema_version     INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_unified_namespace ON unified_memories(namespace_id);
CREATE INDEX IF NOT EXISTS idx_unified_type ON unified_memories(memory_type);
CREATE INDEX IF NOT EXISTS idx_unified_agent ON unified_memories(agent_id);
"""
_V9_SCHEMA = """
CREATE TABLE IF NOT EXISTS integrity_memories (
    memory_id          TEXT PRIMARY KEY,
    source_id          TEXT NOT NULL DEFAULT '',
    source_agent_id    TEXT NOT NULL DEFAULT '',
    content_preview    TEXT NOT NULL DEFAULT '',
    creation_timestamp TEXT NOT NULL,
    last_verified_timestamp TEXT NOT NULL DEFAULT '',
    evidence_refs_json TEXT NOT NULL DEFAULT '[]',
    confidence         REAL NOT NULL DEFAULT 0,
    verification_status TEXT NOT NULL DEFAULT 'UNVERIFIED',
    temporal_validity_json TEXT NOT NULL DEFAULT '{}',
    provenance_json    TEXT NOT NULL DEFAULT '{}',
    version            INTEGER NOT NULL DEFAULT 1,
    integrity_score    REAL NOT NULL DEFAULT 0,
    namespace_id       TEXT NOT NULL DEFAULT '',
    metadata_json      TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS evidence_records (
    evidence_id      TEXT PRIMARY KEY,
    memory_id        TEXT NOT NULL,
    source_id        TEXT NOT NULL DEFAULT '',
    evidence_type    TEXT NOT NULL DEFAULT 'DOCUMENT',
    content_preview  TEXT NOT NULL DEFAULT '',
    integrity_hash   TEXT NOT NULL DEFAULT '',
    valid_from       TEXT NOT NULL DEFAULT '',
    valid_until      TEXT NOT NULL DEFAULT '',
    trust_level      TEXT NOT NULL DEFAULT 'SOURCE_UNVERIFIED',
    created_at       TEXT NOT NULL,
    metadata_json    TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS verification_runs (
    run_id           TEXT PRIMARY KEY,
    memory_id        TEXT NOT NULL,
    strategy         TEXT NOT NULL,
    result           TEXT NOT NULL DEFAULT 'FAILED',
    score            REAL NOT NULL DEFAULT 0,
    reasons_json     TEXT NOT NULL DEFAULT '[]',
    evidence_json    TEXT NOT NULL DEFAULT '{}',
    latency_ms       REAL NOT NULL DEFAULT 0,
    verified_by      TEXT NOT NULL DEFAULT '',
    timestamp        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trust_transitions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id        TEXT NOT NULL,
    from_state       TEXT NOT NULL,
    to_state         TEXT NOT NULL,
    reason           TEXT NOT NULL DEFAULT '',
    actor            TEXT NOT NULL DEFAULT '',
    policy_version   TEXT NOT NULL DEFAULT '',
    timestamp        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS revalidation_schedule (
    memory_id        TEXT PRIMARY KEY,
    priority         REAL NOT NULL DEFAULT 0,
    due_at           TEXT NOT NULL,
    reason           TEXT NOT NULL DEFAULT '',
    attempts         INTEGER NOT NULL DEFAULT 0,
    status           TEXT NOT NULL DEFAULT 'PENDING'
);
CREATE TABLE IF NOT EXISTS quarantine_records (
    memory_id        TEXT PRIMARY KEY,
    reason           TEXT NOT NULL DEFAULT '',
    evidence_json    TEXT NOT NULL DEFAULT '{}',
    quarantined_by   TEXT NOT NULL DEFAULT '',
    quarantined_at   TEXT NOT NULL,
    restored_at      TEXT NOT NULL DEFAULT '',
    status           TEXT NOT NULL DEFAULT 'QUARANTINED'
);
CREATE TABLE IF NOT EXISTS verification_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type  TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    timestamp   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_integrity_status ON integrity_memories(verification_status);
CREATE INDEX IF NOT EXISTS idx_evidence_mem ON evidence_records(memory_id);
CREATE INDEX IF NOT EXISTS idx_verify_mem ON verification_runs(memory_id);
CREATE INDEX IF NOT EXISTS idx_reval_due ON revalidation_schedule(due_at);
"""
_V8_SCHEMA = """
CREATE TABLE IF NOT EXISTS dist_agents (
    agent_id         TEXT PRIMARY KEY,
    owner_id         TEXT NOT NULL DEFAULT '',
    role             TEXT NOT NULL DEFAULT 'worker',
    tenant_id        TEXT NOT NULL DEFAULT 'default',
    capabilities_json TEXT NOT NULL DEFAULT '[]',
    joined_at        TEXT NOT NULL,
    status           TEXT NOT NULL DEFAULT 'ACTIVE',
    metadata_json    TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS dist_namespaces (
    namespace_id     TEXT PRIMARY KEY,
    owner_agent_id   TEXT NOT NULL,
    tenant_id        TEXT NOT NULL DEFAULT 'default',
    scope            TEXT NOT NULL DEFAULT 'private_agent',
    access_policy_json TEXT NOT NULL DEFAULT '{}',
    created_at       TEXT NOT NULL,
    metadata_json    TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS dist_memories (
    memory_id        TEXT PRIMARY KEY,
    namespace_id     TEXT NOT NULL,
    owner_agent_id   TEXT NOT NULL,
    content_reference TEXT NOT NULL DEFAULT '',
    semantic_descriptor TEXT NOT NULL DEFAULT '',
    provenance_json  TEXT NOT NULL DEFAULT '{}',
    confidence       REAL NOT NULL DEFAULT 0,
    version          INTEGER NOT NULL DEFAULT 1,
    timestamp        TEXT NOT NULL,
    access_policy_json TEXT NOT NULL DEFAULT '{}',
    sync_state       TEXT NOT NULL DEFAULT 'LOCAL',
    integrity_hash   TEXT NOT NULL DEFAULT '',
    metadata_json    TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS dist_permissions (
    memory_id        TEXT NOT NULL,
    agent_id         TEXT NOT NULL,
    permission       TEXT NOT NULL,
    granted_by       TEXT NOT NULL DEFAULT '',
    granted_at       TEXT NOT NULL,
    PRIMARY KEY (memory_id, agent_id, permission)
);
CREATE TABLE IF NOT EXISTS dist_sync_operations (
    op_id            TEXT PRIMARY KEY,
    memory_id        TEXT NOT NULL,
    source_agent     TEXT NOT NULL DEFAULT '',
    target_agent     TEXT NOT NULL DEFAULT '',
    operation        TEXT NOT NULL,
    status           TEXT NOT NULL DEFAULT 'PENDING',
    attempts         INTEGER NOT NULL DEFAULT 0,
    idempotency_key  TEXT NOT NULL UNIQUE,
    error            TEXT NOT NULL DEFAULT '',
    created_at       TEXT NOT NULL,
    completed_at     TEXT NOT NULL DEFAULT '',
    metadata_json    TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS dist_conflicts (
    conflict_id      TEXT PRIMARY KEY,
    memory_id        TEXT NOT NULL,
    other_memory_id  TEXT NOT NULL DEFAULT '',
    category         TEXT NOT NULL,
    detected_by      TEXT NOT NULL DEFAULT '',
    resolution_policy TEXT NOT NULL DEFAULT '',
    resolution       TEXT NOT NULL DEFAULT 'UNRESOLVED',
    created_at       TEXT NOT NULL,
    resolved_at      TEXT NOT NULL DEFAULT '',
    metadata_json    TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS dist_events (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type       TEXT NOT NULL,
    payload_json     TEXT NOT NULL DEFAULT '{}',
    timestamp        TEXT NOT NULL,
    idempotency_key  TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_dist_mem_namespace ON dist_memories(namespace_id);
CREATE INDEX IF NOT EXISTS idx_dist_mem_owner ON dist_memories(owner_agent_id);
CREATE INDEX IF NOT EXISTS idx_dist_perm_agent ON dist_permissions(agent_id);
CREATE INDEX IF NOT EXISTS idx_dist_sync_mem ON dist_sync_operations(memory_id);
"""
_V7_SCHEMA = """
CREATE TABLE IF NOT EXISTS telemetry_events (
    event_id       TEXT PRIMARY KEY,
    timestamp      TEXT NOT NULL,
    session_id     TEXT NOT NULL DEFAULT '',
    task_id        TEXT NOT NULL DEFAULT '',
    memory_id      TEXT NOT NULL DEFAULT '',
    operation      TEXT NOT NULL,
    resource_bytes INTEGER NOT NULL DEFAULT 0,
    latency_ms     REAL NOT NULL DEFAULT 0,
    outcome        TEXT NOT NULL DEFAULT '',
    policy_version TEXT NOT NULL DEFAULT '',
    payload_json   TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_telemetry_type ON telemetry_events(operation);
CREATE INDEX IF NOT EXISTS idx_telemetry_task ON telemetry_events(task_id);
CREATE TABLE IF NOT EXISTS policy_versions (
    version     TEXT PRIMARY KEY,
    policy_type TEXT NOT NULL,
    config_json TEXT NOT NULL DEFAULT '{}',
    created_at  TEXT NOT NULL,
    active      INTEGER NOT NULL DEFAULT 0,
    rollback_of TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS policy_stats (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    version    TEXT NOT NULL,
    signal     TEXT NOT NULL,
    value      REAL NOT NULL DEFAULT 0,
    samples    INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memory_decisions (
    decision_id     TEXT PRIMARY KEY,
    timestamp       TEXT NOT NULL,
    session_id      TEXT NOT NULL DEFAULT '',
    task_id         TEXT NOT NULL DEFAULT '',
    action          TEXT NOT NULL,
    policy_version  TEXT NOT NULL DEFAULT '',
    reason          TEXT NOT NULL DEFAULT '',
    alternatives_json TEXT NOT NULL DEFAULT '[]',
    estimated_cost  REAL NOT NULL DEFAULT 0,
    actual_cost     REAL NOT NULL DEFAULT -1,
    expected_benefit REAL NOT NULL DEFAULT 0,
    actual_outcome  TEXT NOT NULL DEFAULT '',
    confidence      REAL NOT NULL DEFAULT 0,
    improved        INTEGER NOT NULL DEFAULT -1,
    payload_json    TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    seed          INTEGER NOT NULL DEFAULT 0,
    policy        TEXT NOT NULL DEFAULT '',
    trials        INTEGER NOT NULL DEFAULT 1,
    results_json  TEXT NOT NULL DEFAULT '{}',
    created_at    TEXT NOT NULL
);
"""
_V6_SCHEMA = """
CREATE TABLE IF NOT EXISTS media_assets (
    asset_id             TEXT PRIMARY KEY,
    tenant_id            TEXT NOT NULL DEFAULT 'default',
    session_id           TEXT NOT NULL DEFAULT '',
    source_type          TEXT NOT NULL,
    media_type           TEXT NOT NULL,
    mime_type            TEXT NOT NULL DEFAULT '',
    file_size            INTEGER NOT NULL DEFAULT 0,
    checksum             TEXT NOT NULL,
    storage_location     TEXT NOT NULL,
    original_filename    TEXT NOT NULL DEFAULT '',
    created_at           TEXT NOT NULL,
    captured_at          TEXT NOT NULL DEFAULT '',
    ingestion_status     TEXT NOT NULL DEFAULT 'REGISTERED',
    retention_policy     TEXT NOT NULL DEFAULT 'inherit',
    access_permissions_json TEXT NOT NULL DEFAULT '{}',
    metadata_json        TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS evidence_units (
    evidence_id       TEXT PRIMARY KEY,
    asset_id          TEXT NOT NULL,
    modality          TEXT NOT NULL,
    representation_type TEXT NOT NULL,
    source_hash       TEXT NOT NULL DEFAULT '',
    parent_evidence_id TEXT NOT NULL DEFAULT '',
    session_id        TEXT NOT NULL DEFAULT '',
    task_id           TEXT NOT NULL DEFAULT '',
    agent_id          TEXT NOT NULL DEFAULT '',
    tenant_id         TEXT NOT NULL DEFAULT 'default',
    source_reference  TEXT NOT NULL DEFAULT '',
    source_location   TEXT NOT NULL DEFAULT '',
    timestamp_start   REAL NOT NULL DEFAULT -1,
    timestamp_end     REAL NOT NULL DEFAULT -1,
    document_page     INTEGER NOT NULL DEFAULT -1,
    bounding_box_json TEXT NOT NULL DEFAULT '{}',
    sequence_index    INTEGER NOT NULL DEFAULT 0,
    content_reference TEXT NOT NULL DEFAULT '',
    embedding_reference TEXT NOT NULL DEFAULT '',
    encoder_fingerprint TEXT NOT NULL DEFAULT '',
    extraction_method TEXT NOT NULL DEFAULT '',
    extraction_status TEXT NOT NULL DEFAULT 'PENDING',
    evidence_quality  REAL NOT NULL DEFAULT 0,
    provenance_json   TEXT NOT NULL DEFAULT '{}',
    access_scope      TEXT NOT NULL DEFAULT 'session',
    created_at        TEXT NOT NULL,
    version           INTEGER NOT NULL DEFAULT 1,
    metadata_json     TEXT NOT NULL DEFAULT '{}',
    modality_fields_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS cross_modal_relationships (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    source_node       TEXT NOT NULL,
    target_node       TEXT NOT NULL,
    relation_type     TEXT NOT NULL,
    evidence_refs_json TEXT NOT NULL DEFAULT '[]',
    origin            TEXT NOT NULL DEFAULT '',
    confidence        REAL NOT NULL DEFAULT 0,
    verification_state TEXT NOT NULL DEFAULT 'UNVERIFIED',
    created_at        TEXT NOT NULL,
    metadata_json     TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS multimodal_embeddings (
    embedding_id        TEXT PRIMARY KEY,
    evidence_id         TEXT NOT NULL,
    modality            TEXT NOT NULL,
    encoder_id          TEXT NOT NULL,
    encoder_version     TEXT NOT NULL,
    dimension           INTEGER NOT NULL,
    normalization       TEXT NOT NULL DEFAULT 'l2',
    similarity_metric   TEXT NOT NULL DEFAULT 'cosine',
    vector_json         TEXT NOT NULL DEFAULT '[]',
    shared_space        INTEGER NOT NULL DEFAULT 0,
    created_at          TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS multimodal_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type  TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    timestamp   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_assets_tenant ON media_assets(tenant_id);
CREATE INDEX IF NOT EXISTS idx_assets_session ON media_assets(session_id);
CREATE INDEX IF NOT EXISTS idx_evidence_asset ON evidence_units(asset_id);
CREATE INDEX IF NOT EXISTS idx_evidence_modality ON evidence_units(modality);
CREATE INDEX IF NOT EXISTS idx_evidence_time ON evidence_units(timestamp_start, timestamp_end);
CREATE INDEX IF NOT EXISTS idx_cm_source ON cross_modal_relationships(source_node);
CREATE INDEX IF NOT EXISTS idx_cm_target ON cross_modal_relationships(target_node);
"""
_V3_SCHEMA = """
CREATE TABLE IF NOT EXISTS kv_cache_objects (
    cache_address   TEXT PRIMARY KEY,
    object_id       TEXT NOT NULL,
    cache_key       TEXT NOT NULL,
    manifest_json   TEXT NOT NULL,
    state           TEXT NOT NULL,
    tier            TEXT NOT NULL,
    byte_size       INTEGER NOT NULL,
    session_id      TEXT NOT NULL,
    tenant_id       TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    last_accessed   TEXT NOT NULL,
    reuse_count     INTEGER NOT NULL DEFAULT 0,
    version         INTEGER NOT NULL DEFAULT 1,
    metadata_json   TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_kv_key ON kv_cache_objects(cache_key);
CREATE TABLE IF NOT EXISTS kv_materializations (
    materialization_id TEXT PRIMARY KEY,
    cache_address      TEXT NOT NULL,
    prompt_fingerprint TEXT NOT NULL,
    session_id         TEXT NOT NULL,
    task_id            TEXT NOT NULL,
    page_ids           TEXT NOT NULL,
    created_at         TEXT NOT NULL,
    metadata_json      TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS kv_page_associations (
    page_id            TEXT NOT NULL,
    materialization_id TEXT NOT NULL,
    cache_address      TEXT NOT NULL,
    created_at         TEXT NOT NULL,
    PRIMARY KEY (page_id, materialization_id)
);
CREATE TABLE IF NOT EXISTS kv_events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    payload    TEXT NOT NULL,
    timestamp  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memory_events (
    event_id          TEXT PRIMARY KEY,
    session_id        TEXT NOT NULL,
    task_id           TEXT NOT NULL,
    agent_id          TEXT NOT NULL,
    tenant_id         TEXT NOT NULL,
    event_type        TEXT NOT NULL,
    content_reference TEXT NOT NULL DEFAULT '',
    source_reference  TEXT NOT NULL DEFAULT '',
    timestamp         TEXT NOT NULL,
    privacy_class     TEXT NOT NULL DEFAULT 'internal',
    integrity_hash    TEXT NOT NULL DEFAULT '',
    payload_json      TEXT NOT NULL DEFAULT '{}',
    metadata_json     TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS episodes (
    episode_id       TEXT PRIMARY KEY,
    session_id       TEXT NOT NULL,
    task_id          TEXT NOT NULL,
    objective        TEXT NOT NULL DEFAULT '',
    summary          TEXT NOT NULL DEFAULT '',
    entities_json    TEXT NOT NULL DEFAULT '[]',
    event_ids_json   TEXT NOT NULL DEFAULT '[]',
    outcome          TEXT NOT NULL DEFAULT '',
    success          INTEGER NOT NULL DEFAULT 0,
    lessons          TEXT NOT NULL DEFAULT '',
    source_refs_json TEXT NOT NULL DEFAULT '[]',
    created_at       TEXT NOT NULL,
    completed_at     TEXT NOT NULL DEFAULT '',
    lifecycle_state  TEXT NOT NULL DEFAULT 'OBSERVED',
    metadata_json    TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS semantic_facts (
    fact_id                    TEXT PRIMARY KEY,
    subject                    TEXT NOT NULL,
    predicate                  TEXT NOT NULL,
    object                     TEXT NOT NULL,
    statement                  TEXT NOT NULL,
    supporting_event_ids_json  TEXT NOT NULL DEFAULT '[]',
    supporting_document_ids_json TEXT NOT NULL DEFAULT '[]',
    evidence_status            TEXT NOT NULL DEFAULT 'SOURCE_UNVERIFIED',
    source_type                TEXT NOT NULL DEFAULT 'MODEL_INFERRED',
    confidence_json            TEXT NOT NULL DEFAULT '{}',
    valid_from                 TEXT NOT NULL DEFAULT '',
    valid_until                TEXT NOT NULL DEFAULT '',
    observed_at                TEXT NOT NULL DEFAULT '',
    recorded_at                TEXT NOT NULL,
    scope                      TEXT NOT NULL DEFAULT 'session',
    privacy_class              TEXT NOT NULL DEFAULT 'internal',
    version                    INTEGER NOT NULL DEFAULT 1,
    lifecycle_state            TEXT NOT NULL DEFAULT 'CANDIDATE',
    superseded_by              TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS procedures (
    procedure_id         TEXT PRIMARY KEY,
    name                 TEXT NOT NULL,
    purpose              TEXT NOT NULL DEFAULT '',
    context_json         TEXT NOT NULL DEFAULT '[]',
    preconditions_json   TEXT NOT NULL DEFAULT '[]',
    permissions_json     TEXT NOT NULL DEFAULT '[]',
    steps_json           TEXT NOT NULL DEFAULT '[]',
    expected_result      TEXT NOT NULL DEFAULT '',
    failure_modes_json   TEXT NOT NULL DEFAULT '[]',
    supporting_episodes_json TEXT NOT NULL DEFAULT '[]',
    validations_json     TEXT NOT NULL DEFAULT '[]',
    version              INTEGER NOT NULL DEFAULT 1,
    last_success         TEXT NOT NULL DEFAULT '',
    success_count        INTEGER NOT NULL DEFAULT 0,
    failure_count        INTEGER NOT NULL DEFAULT 0,
    lifecycle_state      TEXT NOT NULL DEFAULT 'CANDIDATE',
    created_at           TEXT NOT NULL,
    metadata_json        TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS consolidation_candidates (
    candidate_id         TEXT PRIMARY KEY,
    source_event_ids_json TEXT NOT NULL DEFAULT '[]',
    episode_id           TEXT NOT NULL DEFAULT '',
    proposed_type        TEXT NOT NULL,
    content_json         TEXT NOT NULL DEFAULT '{}',
    signals_json         TEXT NOT NULL DEFAULT '{}',
    utility              REAL NOT NULL DEFAULT 0,
    decision             TEXT NOT NULL DEFAULT 'PENDING',
    reason               TEXT NOT NULL DEFAULT '',
    policy_version       TEXT NOT NULL DEFAULT 'v1',
    created_at           TEXT NOT NULL,
    reviewed_at          TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS conflicts (
    conflict_id   TEXT PRIMARY KEY,
    fact_a        TEXT NOT NULL,
    fact_b        TEXT NOT NULL,
    category      TEXT NOT NULL,
    resolution    TEXT NOT NULL DEFAULT 'UNRESOLVED',
    reason        TEXT NOT NULL DEFAULT '',
    created_at    TEXT NOT NULL,
    resolved_at   TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS memory_lineage (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    parent_id    TEXT NOT NULL,
    child_id     TEXT NOT NULL,
    relation     TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memory_states (
    memory_id      TEXT PRIMARY KEY,
    memory_type    TEXT NOT NULL,
    lifecycle_state TEXT NOT NULL,
    scope          TEXT NOT NULL DEFAULT 'session',
    owner_id       TEXT NOT NULL DEFAULT '',
    version        INTEGER NOT NULL DEFAULT 1,
    updated_at     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS snapshots (
    snapshot_id   TEXT PRIMARY KEY,
    payload_json  TEXT NOT NULL,
    checksum      TEXT NOT NULL,
    policy_version TEXT NOT NULL DEFAULT 'v1',
    created_at    TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS sessions (
    session_id   TEXT PRIMARY KEY,
    user_id      TEXT NOT NULL DEFAULT '',
    project_id   TEXT NOT NULL DEFAULT '',
    tenant_id    TEXT NOT NULL DEFAULT 'default',
    started_at   TEXT NOT NULL,
    closed_at    TEXT NOT NULL DEFAULT '',
    context_json TEXT NOT NULL DEFAULT '{}',
    status       TEXT NOT NULL DEFAULT 'ACTIVE'
);
CREATE TABLE IF NOT EXISTS agents (
    agent_id      TEXT PRIMARY KEY,
    owner_id      TEXT NOT NULL DEFAULT '',
    tenant_id     TEXT NOT NULL DEFAULT 'default',
    permissions_json TEXT NOT NULL DEFAULT '{}',
    scope_json    TEXT NOT NULL DEFAULT '[]',
    created_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memory_access (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id  TEXT NOT NULL,
    agent_id   TEXT NOT NULL,
    session_id TEXT NOT NULL,
    action     TEXT NOT NULL,
    allowed    INTEGER NOT NULL,
    reason     TEXT NOT NULL DEFAULT '',
    timestamp  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type  TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    timestamp   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mem_events_session ON memory_events(session_id);
CREATE INDEX IF NOT EXISTS idx_mem_events_task ON memory_events(task_id);
CREATE INDEX IF NOT EXISTS idx_mem_events_agent ON memory_events(agent_id);
CREATE INDEX IF NOT EXISTS idx_mem_events_type ON memory_events(event_type);
CREATE INDEX IF NOT EXISTS idx_episodes_session ON episodes(session_id);
CREATE INDEX IF NOT EXISTS idx_facts_scope ON semantic_facts(scope);
CREATE INDEX IF NOT EXISTS idx_facts_state ON semantic_facts(lifecycle_state);
CREATE INDEX IF NOT EXISTS idx_facts_valid ON semantic_facts(valid_from, valid_until);
CREATE INDEX IF NOT EXISTS idx_facts_subject ON semantic_facts(subject);
CREATE INDEX IF NOT EXISTS idx_procedures_state ON procedures(lifecycle_state);
CREATE INDEX IF NOT EXISTS idx_lineage_child ON memory_lineage(child_id);
CREATE INDEX IF NOT EXISTS idx_access_memory ON memory_access(memory_id);
CREATE TABLE IF NOT EXISTS kv_transfers (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    transfer_id   TEXT NOT NULL UNIQUE,
    cache_address TEXT NOT NULL,
    source_tier   TEXT NOT NULL,
    dest_tier     TEXT NOT NULL,
    status        TEXT NOT NULL,
    byte_count    INTEGER NOT NULL DEFAULT 0,
    duration_ms   REAL NOT NULL DEFAULT 0,
    created_at    TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);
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
            self._conn.executescript(
                _DOCUMENT_SCHEMA + _PAGE_SCHEMA + _EXTRA_SCHEMA + _V2_SCHEMA
                + _V3_SCHEMA + _V6_SCHEMA + _V7_SCHEMA + _V8_SCHEMA + _V9_SCHEMA
                + _V10_SCHEMA
            )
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

    # -- v0.2: page graph --------------------------------------------------
    def add_relationship(
        self,
        source_page_id: str,
        target_page_id: str,
        relation_type: str,
        score: float,
        evidence: str,
        origin: str,
        verified: bool,
        created_at: str,
    ) -> None:
        if not 0.0 <= score <= 1.0:
            raise ValueError("Relationship score must be in [0, 1]")
        if source_page_id == target_page_id:
            raise ValueError("Self-relationships are not allowed")
        with self._lock:
            self._conn.execute(
                """INSERT INTO page_relationships
                   (source_page_id, target_page_id, relation_type, score,
                    evidence, origin, verified, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(source_page_id, target_page_id, relation_type)
                   DO UPDATE SET score=excluded.score, evidence=excluded.evidence,
                     origin=excluded.origin, verified=excluded.verified""",
                (
                    source_page_id, target_page_id, relation_type, score,
                    evidence, origin, int(verified), created_at,
                ),
            )
            self._conn.commit()

    def remove_relationship(
        self, source_page_id: str, target_page_id: str, relation_type: str | None = None
    ) -> int:
        with self._lock:
            if relation_type:
                cursor = self._conn.execute(
                    "DELETE FROM page_relationships WHERE source_page_id=? AND "
                    "target_page_id=? AND relation_type=?",
                    (source_page_id, target_page_id, relation_type),
                )
            else:
                cursor = self._conn.execute(
                    "DELETE FROM page_relationships WHERE source_page_id=? AND target_page_id=?",
                    (source_page_id, target_page_id),
                )
            self._conn.commit()
            return cursor.rowcount

    def list_relationships(
        self,
        source_page_id: str | None = None,
        target_page_id: str | None = None,
        relation_type: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM page_relationships WHERE 1=1"
        params: list[Any] = []
        if source_page_id:
            query += " AND source_page_id = ?"
            params.append(source_page_id)
        if target_page_id:
            query += " AND target_page_id = ?"
            params.append(target_page_id)
        if relation_type:
            query += " AND relation_type = ?"
            params.append(relation_type)
        query += " ORDER BY score DESC, target_page_id"
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    # -- v0.3: execution cache metadata -----------------------------------
    def save_kv_object(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO kv_cache_objects
                   (cache_address, object_id, cache_key, manifest_json, state,
                    tier, byte_size, session_id, tenant_id, created_at,
                    last_accessed, reuse_count, version, metadata_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(cache_address) DO UPDATE SET
                     state=excluded.state, tier=excluded.tier,
                     byte_size=excluded.byte_size, last_accessed=excluded.last_accessed,
                     reuse_count=excluded.reuse_count, version=excluded.version,
                     metadata_json=excluded.metadata_json""",
                (
                    record["cache_address"], record["object_id"], record["cache_key"],
                    record["manifest_json"], record["state"], record["tier"],
                    record["byte_size"], record["session_id"], record["tenant_id"],
                    record["created_at"], record["last_accessed"],
                    record["reuse_count"], record["version"], record["metadata_json"],
                ),
            )
            self._conn.commit()

    def get_kv_object(self, cache_address: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM kv_cache_objects WHERE cache_address = ?", (cache_address,)
            ).fetchone()
        return dict(row) if row else None

    def list_kv_objects(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM kv_cache_objects ORDER BY cache_address LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_kv_object(self, cache_address: str) -> bool:
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM kv_cache_objects WHERE cache_address = ?", (cache_address,)
            )
            self._conn.commit()
            return cursor.rowcount > 0

    def save_materialization(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO kv_materializations
                   (materialization_id, cache_address, prompt_fingerprint,
                    session_id, task_id, page_ids, created_at, metadata_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(materialization_id) DO UPDATE SET
                     cache_address=excluded.cache_address,
                     prompt_fingerprint=excluded.prompt_fingerprint""",
                (
                    record["materialization_id"], record["cache_address"],
                    record["prompt_fingerprint"], record["session_id"],
                    record["task_id"], json.dumps(record["page_ids"]),
                    record["created_at"], json.dumps(record.get("metadata", {})),
                ),
            )
            self._conn.commit()

    def list_materializations(
        self, prompt_fingerprint: str | None = None, limit: int = 200
    ) -> list[dict[str, Any]]:
        with self._lock:
            if prompt_fingerprint:
                rows = self._conn.execute(
                    "SELECT * FROM kv_materializations WHERE prompt_fingerprint = ? "
                    "ORDER BY created_at DESC LIMIT ?", (prompt_fingerprint, limit)
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM kv_materializations ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        results = []
        for row in rows:
            data = dict(row)
            data["page_ids"] = json.loads(data["page_ids"])
            data["metadata"] = json.loads(data["metadata_json"] or "{}")
            results.append(data)
        return results

    def associate_page(self, page_id: str, materialization_id: str, cache_address: str) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT OR IGNORE INTO kv_page_associations
                   (page_id, materialization_id, cache_address, created_at)
                   VALUES (?, ?, ?, ?)""",
                (page_id, materialization_id, cache_address, utc_now()),
            )
            self._conn.commit()

    def list_page_associations(self, page_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM kv_page_associations WHERE page_id = ? ORDER BY created_at",
                (page_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_materialization(self, materialization_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "DELETE FROM kv_page_associations WHERE materialization_id = ?",
                (materialization_id,),
            )
            self._conn.execute(
                "DELETE FROM kv_materializations WHERE materialization_id = ?",
                (materialization_id,),
            )
            self._conn.commit()

    def add_kv_event(self, event_type: str, payload: dict[str, Any], timestamp: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO kv_events(event_type, payload, timestamp) VALUES (?, ?, ?)",
                (event_type, json.dumps(payload, ensure_ascii=False, default=str), timestamp),
            )
            self._conn.commit()

    def list_kv_events(self, event_type: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            if event_type:
                rows = self._conn.execute(
                    "SELECT * FROM kv_events WHERE event_type = ? ORDER BY id DESC LIMIT ?",
                    (event_type, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM kv_events ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
        results = []
        for row in rows:
            data = dict(row)
            data["payload"] = json.loads(data["payload"])
            results.append(data)
        return results

    def add_kv_transfer(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO kv_transfers
                   (transfer_id, cache_address, source_tier, dest_tier, status,
                    byte_count, duration_ms, created_at, metadata_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(transfer_id) DO UPDATE SET status=excluded.status,
                     byte_count=excluded.byte_count, duration_ms=excluded.duration_ms""",
                (
                    record["transfer_id"], record["cache_address"],
                    record["source_tier"], record["dest_tier"], record["status"],
                    record.get("byte_count", 0), record.get("duration_ms", 0.0),
                    record["created_at"], json.dumps(record.get("metadata", {})),
                ),
            )
            self._conn.commit()

    def list_kv_transfers(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM kv_transfers ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        results = []
        for row in rows:
            data = dict(row)
            data["metadata"] = json.loads(data["metadata_json"] or "{}")
            results.append(data)
        return results

    # -- v0.2: learning / history -----------------------------------------
    def add_access(
        self, session_id: str, task_id: str, page_id: str, event_type: str, timestamp: str
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO access_history(session_id, task_id, page_id, event_type, timestamp) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_id, task_id, page_id, event_type, timestamp),
            )
            self._conn.commit()

    def list_access_history(
        self, page_id: str | None = None, limit: int = 200
    ) -> list[dict[str, Any]]:
        with self._lock:
            if page_id:
                rows = self._conn.execute(
                    "SELECT * FROM access_history WHERE page_id = ? "
                    "ORDER BY id DESC LIMIT ?", (page_id, limit)
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM access_history ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
        return [dict(r) for r in rows]

    def add_prediction(self, prediction: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO predictions
                   (id, session_id, task_id, page_id, score, confidence,
                    signals, reason, subgoal, outcome, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    prediction["prediction_id"], prediction["session_id"],
                    prediction["task_id"], prediction["page_id"],
                    prediction["prediction_score"], prediction["confidence"],
                    json.dumps(prediction["contributing_signals"]),
                    prediction["reason"], prediction.get("predicted_subgoal", ""),
                    prediction.get("outcome", "pending"), prediction["prediction_timestamp"],
                ),
            )
            self._conn.commit()

    def update_prediction_outcome(self, prediction_id: str, outcome: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE predictions SET outcome = ? WHERE id = ?", (outcome, prediction_id)
            )
            self._conn.commit()

    def list_predictions(
        self, task_id: str | None = None, limit: int = 200
    ) -> list[dict[str, Any]]:
        with self._lock:
            if task_id:
                rows = self._conn.execute(
                    "SELECT * FROM predictions WHERE task_id = ? ORDER BY id DESC LIMIT ?",
                    (task_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
        results = []
        for row in rows:
            data = dict(row)
            data["contributing_signals"] = json.loads(data["signals"])
            results.append(data)
        return results

    def add_prefetch_outcome(self, outcome: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO prefetch_outcomes
                   (session_id, task_id, page_id, status, used, wasted,
                    latency_ms, time_to_use_ms, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    outcome["session_id"], outcome["task_id"], outcome["page_id"],
                    outcome["status"], int(outcome.get("used", False)),
                    int(outcome.get("wasted", False)), outcome.get("latency_ms", 0.0),
                    outcome.get("time_to_use_ms", 0.0), outcome["created_at"],
                ),
            )
            self._conn.commit()

    def list_prefetch_outcomes(self, limit: int = 500) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM prefetch_outcomes ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def bump_coaccess(self, page_a: str, page_b: str, timestamp: str) -> None:
        if page_a == page_b:
            return
        first, second = sorted((page_a, page_b))
        with self._lock:
            self._conn.execute(
                """INSERT INTO coaccess(page_a, page_b, count, last_seen) VALUES (?, ?, 1, ?)
                   ON CONFLICT(page_a, page_b) DO UPDATE SET
                     count = count + 1, last_seen = excluded.last_seen""",
                (first, second, timestamp),
            )
            self._conn.commit()

    def list_coaccess(self, min_count: int = 1) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM coaccess WHERE count >= ? ORDER BY count DESC, page_a, page_b",
                (min_count,),
            ).fetchall()
        return [dict(r) for r in rows]

    def bump_counter(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO learning_counters(name, value) VALUES (?, ?) "
                "ON CONFLICT(name) DO UPDATE SET value = value + excluded.value",
                (name, amount),
            )
            self._conn.commit()

    def get_counter(self, name: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM learning_counters WHERE name = ?", (name,)
            ).fetchone()
        return int(row[0]) if row else 0

    def reset_learning(self) -> None:
        """Reset learned statistics without touching documents or pages."""
        with self._lock:
            for table in (
                "page_relationships", "access_history", "predictions",
                "prefetch_outcomes", "coaccess", "page_evidence", "learning_counters",
            ):
                self._conn.execute(f"DELETE FROM {table}")
            self._conn.commit()

    # -- v0.2: provenance --------------------------------------------------
    def save_evidence(self, evidence: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO page_evidence
                   (page_id, document_id, page_index, reason, retrieved_at,
                    source_version, session_id, task_id, prediction_id)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(page_id) DO UPDATE SET
                     document_id=excluded.document_id, page_index=excluded.page_index,
                     reason=excluded.reason, retrieved_at=excluded.retrieved_at,
                     source_version=excluded.source_version, session_id=excluded.session_id,
                     task_id=excluded.task_id, prediction_id=excluded.prediction_id""",
                (
                    evidence["page_id"], evidence["document_id"], evidence["page_index"],
                    evidence["reason"], evidence["retrieved_at"],
                    evidence["source_version"], evidence["session_id"],
                    evidence["task_id"], evidence.get("prediction_id", ""),
                ),
            )
            self._conn.commit()

    def list_evidence(self, page_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if page_id:
                rows = self._conn.execute(
                    "SELECT * FROM page_evidence WHERE page_id = ?", (page_id,)
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM page_evidence").fetchall()
        return [dict(r) for r in rows]
