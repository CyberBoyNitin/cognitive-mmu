# v0.8 → v0.9 Migration

v0.9 is additive. New tables (`integrity_memories`, `evidence_records`,
`verification_runs`, `trust_transitions`, `revalidation_schedule`,
`quarantine_records`, `verification_events`) are created with
`CREATE TABLE IF NOT EXISTS`. No existing table or endpoint changes.

New config defaults: `ENABLE_MEMORY_VERIFICATION=true`,
`TRUST_RETRIEVAL_POLICY=balanced`, exact/structured/semantic/rule-based
strategies enabled, LLM verification disabled. Existing semantic retrieval is
unchanged unless callers opt into `/integrity/retrieve` or `system.integrity`.

`CognitiveMMUSystem` exposes `system.integrity`. `Settings.version` is `0.9`.
