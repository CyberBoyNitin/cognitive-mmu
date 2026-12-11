# v0.7 → v0.8 Migration

v0.8 is additive. New SQLite tables (`dist_agents`, `dist_namespaces`,
`dist_memories`, `dist_permissions`, `dist_sync_operations`, `dist_conflicts`,
`dist_events`) are created with `CREATE TABLE IF NOT EXISTS`. No existing table
is modified or removed.

New config defaults: `ENABLE_DISTRIBUTED_MEMORY=true`, default scope
`private_agent`, hybrid distributed retrieval, `preserve_both` conflict policy,
bounded sync retries. Set `ENABLE_DISTRIBUTED_MEMORY=false` to keep v0.7-only
behavior.

`CognitiveMMUSystem` exposes `system.fabric`. New API `/distributed/*` and CLI
`python -m app.main distributed ...` groups are added; existing commands keep
their semantics. `Settings.version` is now `0.8`.
