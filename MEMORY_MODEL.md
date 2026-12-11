# Unified Memory Model

`UnifiedMemoryRecord` is a thin, versioned envelope. It carries identity,
namespace, owner/agent/task, content reference, descriptor, embedding reference,
memory type, source, provenance, timestamps, version, confidence, verification
status, temporal validity, access policy, storage location and integrity
metadata. Optional fields are not fabricated.

Memory class and residency tier are separate: a semantic fact can be active in
L1, hot in L2, or durable in L3 without changing its type. Original media and
source documents are referenced by path/hash, not embedded in SQLite blobs.

Schema version 1 is created with `CREATE TABLE IF NOT EXISTS`;
`runtime.migrate()` copies v0.4 semantic facts into unified storage idempotently.
