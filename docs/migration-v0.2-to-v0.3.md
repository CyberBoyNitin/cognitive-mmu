# Migration v0.2 → v0.3

v0.3 is additive. All v0.1 and v0.2 modules, endpoints, CLI commands and tests
remain. New SQLite tables are created with `CREATE TABLE IF NOT EXISTS`:

`kv_cache_objects`, `kv_materializations`, `kv_page_associations`, `kv_events`,
`kv_transfers`. No existing table is altered or removed.

New configuration defaults: `KV_CACHE_ENABLED=true`, `KV_RUNTIME=mock`,
`KV_PREFETCH_MODE=conservative`, `KV_REQUIRE_EXACT_COMPATIBILITY=true`,
`KV_ALLOW_CROSS_SESSION_REUSE=false`. Set `KV_CACHE_ENABLED=false` to disable
the whole execution-memory subsystem while retaining v0.2 behaviour.

`InferenceResult` gained optional fields (`execution_results`, expanded
`latency_breakdown_ms`). Existing fields keep their names and meanings.

The offline mock agent and v0.2 predictive semantic paging continue to work.
When KV caching is enabled, each context assembly also performs exact prompt
materialization and a cache lookup before the model call. Setting
`KV_RUNTIME=transformers` requires an installed Transformers model; unsupported
runtimes fall back to mock with an explicit capability report.
