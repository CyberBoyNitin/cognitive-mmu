# Cognitive MMU v0.8 — Distributed Cognitive Memory Fabric

```text
Agent A (research)   Agent B (architecture)   Agent C (testing)
   | private memory      | private memory         | private memory
   +--------- shared namespace (team/project) ----+
                 |
        Distributed Memory Fabric
        - registry (ownership, version, integrity)
        - event ledger (idempotent)
        - RBAC governance (default private)
        - exchange protocol
        - sync / retry / duplicate suppression
        - conflict detection & resolution
        - distributed retrieval + scheduler
                 |
        SQLite (metadata) + existing v0.1-v0.7 subsystems
```

## Four logical layers

1. **Agent-local memory** — private namespace per agent; operates independently when shared layer unavailable.
2. **Shared cognitive memory** — team/project namespaces with explicit grants and original provenance.
3. **Distributed registry** — memory IDs, namespace, version, access policy, sync state, integrity hash.
4. **Coordination layer** — publish/request/share/update/revoke/acknowledge/resolve-conflict plus retrieval and sync.

The registry is a logical component, not a required single point of failure: agents keep working with local memory when shared operations fail.

## Invariants

- Default private; similarity never grants access.
- Original author and provenance survive every update.
- Conflicts are preserved, never silently overwritten.
- Sync is version-based and idempotent.
- Existing v0.1–v0.7 subsystems are unchanged.
