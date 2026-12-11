# Benchmark Capability Matrix — Cognitive MMU v1.0.0

Repository inspected at HEAD `30e5991`. Classification:
**S** = stable and tested, **E** = experimental/incomplete, **U** = unsupported on this host, **N** = not implemented.

| Area | Capability | Class | Evidence / limitation |
|---|---|---|---|
| Semantic memory | pages, descriptors, virtual addresses, page table, SQLite store | S | `app/memory/*`, 164 tests |
| Retrieval | deterministic lexical BM25, descriptor search, graph expansion, hybrid RRF | S | `app/memory/retrieval.py`, hybrid retrieval tests |
| Retrieval | dense vectors via sentence-transformers | U | `sentence_transformers` not installed; lexical fallback |
| Predictive paging | rule/history/task-aware signals, bounded prefetch | S | `app/memory/predictive_paging.py`, `prefetcher.py` |
| Execution cache | manifests, lifecycle, CPU/file tiers, adapters | S | `app/kv/*`, cache tests |
| Execution cache | GPU hardware timing, vLLM, LMCache | U | no CUDA device; no binary wheels for Windows/Python 3.14 |
| Governed memory | episodes, facts, procedures, conflicts, snapshots | S | `app/memory_lifecycle/*`, `app/cognitive/*` |
| Multimodal | asset registry, evidence units, temporal graph, retrieval | S | `app/multimodal/*` |
| Multimodal | real vision/speech/video understanding | E | deterministic mock adapters, labelled unverified |
| Adaptive | telemetry, utility, policy selection, rollback, scheduler | S | `app/adaptive/*` |
| Adaptive | contextual bandit / learned policy | N | designed in ROADMAP, not implemented |
| Distributed | namespaces, RBAC, exchange protocol, sync, conflicts | S (local) | `app/distributed/*`; deterministic local fabric |
| Distributed | network transport, CRDTs, multi-node DB | U/N | not implemented |
| Integrity | evidence verification, trust states, temporal, quarantine | S | `app/integrity/*` |
| Integrity | LLM-assisted verification | E | advisory, disabled by default |
| SDK | `CognitiveRuntime`, schema v1, migration | S | `cognitive_mmu/`, `app/runtime/*` |
| Runtime integrations | transformers in-process cache reuse | E | local `sshleifer/tiny-gpt2`, not a production path |
| External memory systems | Mem0, Letta | U | packages not installed |

Existing result JSON files in `data/` are implementation checks, not scientific baseline comparisons. No benchmark in this design may exercise an E/U/N capability as if it were stable.
