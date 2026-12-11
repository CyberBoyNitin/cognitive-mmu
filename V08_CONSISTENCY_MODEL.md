# v0.8 Consistency Model

v0.8 uses **version-based optimistic concurrency with eventual propagation**.

- Each memory has a monotonically increasing `version`.
- `UPDATE_MEMORY` requires the caller's expected version to match; stale updates are rejected.
- Sync operations are keyed by `(memory_id, version, target_agent)` for idempotency.
- Failed syncs are retried up to `CMMU_DISTRIBUTED_SYNC_RETRIES` times; partial sync never marks the destination as completed.
- Duplicate events are suppressed by content-derived idempotency keys.
- Offline agents continue with private local memory; pending sync operations are recoverable via `retry_pending()`.

Strong consistency is **not** claimed. It is unnecessary for most semantic memory updates, where provenance-preserving conflict detection is safer than overwriting. Operations requiring strict ordering (conflict resolution, permission changes) are applied at the registry synchronously.
