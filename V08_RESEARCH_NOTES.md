# v0.8 Research Notes

## What this release demonstrates

- Independent agent-local memory with selective, authorized sharing.
- Version-based optimistic updates and idempotent sync with retry handling.
- Conflict detection and five resolvable policies; conflicts are preserved in history.
- Provenance-preserving distributed retrieval under RBAC.
- A deterministic three-agent collaboration (research → architecture → testing).

## What is not demonstrated

- No real network transport, multi-node deployment or distributed database.
- No CRDTs, vector clocks or causal consistency guarantees.
- No real LLM agents; the demonstration uses deterministic protocols.
- No global memory; sharing is explicit and scoped.

The registry is implemented in the existing SQLite store for testability. A future backend can replace `LifecycleStore` while keeping the protocol and governance interfaces unchanged. Failure testing simulates disconnection and retry exhaustion locally.
