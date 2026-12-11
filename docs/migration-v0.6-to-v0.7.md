# Migration v0.6 → v0.7

v0.7 is additive. Existing v0.1–v0.6 tables and endpoints remain. New SQLite
tables created with `CREATE TABLE IF NOT EXISTS`: `telemetry_events`,
`policy_versions`, `policy_stats`, `memory_decisions`, `experiments`.

New config defaults enable adaptive optimization with `ADAPTIVE_POLICY=hybrid`,
30-day telemetry retention, bounded feedback learning and scheduler budgets.
Set `ENABLE_ADAPTIVE_OPTIMIZATION=false` to keep v0.6 behaviour; telemetry and
governance remain available.

`CognitiveMMUSystem` exposes `system.adaptive`. New API group `/adaptive/*` and
CLI actions under `python -m app.main cognitive ...`. No existing command or
endpoint changed semantics; `InferenceResult` gains optional adaptive fields
when integrated, while older fields remain unchanged.
