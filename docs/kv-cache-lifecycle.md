# KV Cache Lifecycle (v0.3)

States: `ALLOCATED`, `PREFILLING`, `ACTIVE`, `HOT`, `OFFLOADING`, `OFFLOADED`,
`RESTORING`, `EVICTION_PENDING`, `EVICTED`, `INVALID`, `EXPIRED`, `ERROR`.

```text
ALLOCATED -> PREFILLING -> ACTIVE -> OFFLOADING -> OFFLOADED
                             |           |            |
                             |           |            +-> RESTORING -> ACTIVE
                             |           +-> ERROR
                             +-> HOT -> OFFLOADING -> OFFLOADED -> RESTORING
                                                   -> NVMe via CPU tier
```

`CacheLifecycle.transition_state()` validates every edge. Pinned objects and
objects with active references cannot transition to `EVICTED`,
`EVICTION_PENDING` or `INVALID`. Failed transfers move the object to `ERROR`
and never mark the destination tier resident.

Reference counting: `acquire_reference()` / `release_reference()`.
`is_protected()` combines pins and live references. Runtime shutdown cancels
queued transfers and clears in-process adapter state.

NVMe objects are stored as a single atomic envelope containing the manifest,
manifest fingerprint, byte length, checksum and base64 payload. `recover()`
removes partial `.cmmu_kv_*` temp files and corrupt envelopes on startup.
Expired objects can be moved to `EXPIRED` using configured retention hours.
