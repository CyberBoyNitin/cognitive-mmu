# Distributed Memory

`runtime.distributed` exposes the v0.8 local fabric: agent-local namespaces,
team/shared namespaces, version-based optimistic updates, RBAC with default
private access, idempotent events, retryable sync and conflict resolution.
No network transport, CRDTs or multi-node database is used; those are explicit
research directions. See `V08_DISTRIBUTED_PROTOCOL.md` and
`V08_CONSISTENCY_MODEL.md`.
