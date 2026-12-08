# Migration v0.3 → v0.4

v0.4 is additive. Existing v0.1–v0.3 tables and endpoints remain unchanged.
`PageStore` is subclassed by `LifecycleStore`, which creates new tables with
`CREATE TABLE IF NOT EXISTS`:

`memory_events`, `episodes`, `semantic_facts`, `procedures`,
`consolidation_candidates`, `conflicts`, `memory_lineage`, `memory_states`,
`snapshots`, `sessions`, `agents`, `memory_access`, `audit_events`.

Indexes cover memory id, session/task/agent/tenant, scope, lifecycle state,
temporal intervals, subject and lineage child. No existing data is reset.

New configuration defaults: event ledger, episodic/semantic/procedural memory,
consolidation, governance, conflict resolution, lineage, snapshots and
cross-session recall are enabled; multi-agent memory is disabled; provenance
and high-risk approval are required; default scope is private session.

`InferenceResult` gained an optional `cognitive_result` field. The
`CognitiveMemoryController` is available as `system.cognitive`. Existing
v0.1–v0.3 CLI/API commands still work; v0.4 adds `cognitive`, `memory events`,
`memory consolidate`, and related inspection commands.
