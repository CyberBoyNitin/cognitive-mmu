# v1.0 Repository Audit — Cognitive MMU

Date: 2026-12-11 · HEAD: `e1d9e2d` · Version at audit: 0.9 · Tree: clean.

## Classification legend
1 = implemented and tested; 2 = implemented but incomplete; 3 = experimental; 4 = designed only; 5 = missing.

| Version / subsystem | Class | Evidence / limitation |
|---|---|---|
| v0.1 semantic pages, allocator, page table, SQLite store | 1 | `app/memory/*`, allocator/table/store tests |
| v0.2 predictive paging, prefetch, page graph, adaptive cache, hybrid retrieval | 1 | `app/memory/*`, tests; some signals are mock/local |
| v0.3 KV virtualization, lifecycle, transfers, adapters | 1/3 | mock + real file transfers tested; GPU simulated, vLLM/LMCache detection-only |
| v0.4 governed memory, episodes, facts, procedures, verification governance | 1 | `app/memory_lifecycle/*`, `app/cognitive/*`; LLM consolidation advisory |
| v0.5 Unified Cognitive Runtime (named in history) | 5 | never implemented as a distinct release; v1.0 creates the actual unified runtime |
| v0.6 multimodal assets, evidence, image/audio/video/doc engines | 1/3 | registry/retrieval/temporal tested; extraction adapters are deterministic mocks |
| v0.7 adaptive telemetry, optimizer, cache policies, scheduler, feedback | 1/2 | deterministic baseline + utility selection tested; contextual bandit stage not implemented |
| v0.8 distributed fabric, namespaces, RBAC, sync, conflicts | 1/3 | local deterministic fabric tested; no real network transport/CRDTs |
| v0.9 integrity, evidence verification, trust states, temporal, quarantine | 1/3 | tested; LLM verification optional/advisory, no tamper-proof ledger |
| Developer SDK / unified runtime | 5 | no stable public `cognitive_mmu` package before v1.0 |
| Reference application / examples | 5 | absent |
| CI workflow | 5 | absent |
| Stable versioning / changelog / release notes | 5 | absent |

## Storage
SQLite via `LifecycleStore` (PageStore subclass). Tables cover documents/pages, graph/learning, KV metadata, governed memory, multimodal, telemetry/policy, distributed fabric, and integrity. Media files are stored on disk, not in DB blobs.

## Baseline
149 tests pass (`pytest -q`, 644.9 s). Integrity benchmark: standard and governed retrieval precision 0.5 with false acceptance 1.0; trust-aware precision 1.0, false acceptance 0.0, outdated and contradiction detection true.

No proposed capability is counted as implemented without source and tests.
