# Migration Guide

v1.0 adds `unified_memories` and the SDK; all v0.1–v0.9 tables, APIs and CLI
commands remain. `RuntimeConfig.schema_version = 1`.

From v0.9: call `await runtime.migrate()` (idempotently copies governed semantic
facts into unified memory with provenance) or `python -m app.main runtime migrate`.

From v0.1–v0.8: no data migration is required; the unified runtime reads
existing SQLite tables through the same `LifecycleStore`. Experimental adapters
remain optional; set `ENABLE_*` flags to preserve earlier behavior.
