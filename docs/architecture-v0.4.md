# Architecture v0.4 — Governed Cognitive Memory

## Semantic memory vs execution memory

v0.3 separated semantic pages from KV-cache execution state. v0.4 adds four
**logical** memory classes on top, while keeping L1/L2/L3 as residency tiers:

- **Working memory** — current goal, plan, conversation, active pages and
  evidence; bounded by the existing strict L1 token budget.
- **Episodic memory** — immutable event ledger plus grouped episodes that
  preserve original events, outcomes and corrections.
- **Semantic memory** — fact-level records (`subject`, `predicate`, `object`)
  with provenance, evidence status, scopes, temporal validity and versions.
- **Procedural memory** — candidate procedures promoted only after repeated
  validation; executions are references, not arbitrary code execution.
- **Execution memory** — the unchanged v0.3 KV-cache subsystem. Raw KV tensors
  are never converted into durable semantic memory.

Memory class ≠ residency tier. An episodic record can live in L3 while a short
summary sits in L1.

## Cognitive Memory Controller

`app/cognitive/controller.py` owns orchestration and delegates to specialized
modules: event store, episodic memory, semantic facts, procedures,
consolidation, promotion gates, governance, conflict resolution, forgetting,
lineage, sessions/agents, retrieval v3, policy optimizer and snapshots.

Every important transition is audited with memory id, type, session, task,
agent, scope, reason and policy version. The controller enforces provenance,
access permissions, memory-type boundaries and the L1 budget.

## Lifecycle

Events → episodes → candidates → gates → validated facts/procedures → active
durable memory → dormant/archived/superseded → eligible rollback or deletion.

Deletion propagates through the lineage graph to dependents and invalidates
eligible execution-cache materializations; the payload is not retained in audit
logs. Archival and deletion are distinct operations.

## Inspector and retrieval fusion

A local operator UI at `/inspector` exposes the ten required sections and calls
only live endpoints (approve/reject, conflict resolution, lineage, snapshots).
`MemoryRetrievalV3.retrieve_with_provenance()` applies RRF fusion over semantic
facts, episodes, validated procedures and v0.2 hybrid page candidates, with
entity, temporal, trust, graph and lifecycle signals. Provenance and scope
filters run before fusion, so similarity never grants access.

## Boundaries

No model fine-tuning, no human-like memory claim, no recurrence-only trust,
no silent conflict overwrite, no KV-to-semantic conversion, and no bypass of
v0.3 compatibility checks. A governed memory decision is a deterministic
policy outcome that may use model reasoning only as untrusted proposal input.
