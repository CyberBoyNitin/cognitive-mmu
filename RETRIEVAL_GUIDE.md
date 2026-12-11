# Retrieval Guide

`runtime.memory.retrieve(query, namespace, top_k)` uses deterministic lexical
scoring over descriptors and content references. It excludes quarantined and
rejected memories and touches `last_accessed_timestamp`.

`runtime.retrieve_trusted(query, policy)` adds v0.9 trust policies:
`strict` (VERIFIED only), `balanced` (VERIFIED + PARTIALLY_VERIFIED),
`exploratory` (also shows uncertainty and conflicts). Similarity never overrides
verification status.

Hybrid BM25/dense retrieval, graph expansion and multimodal retrieval remain
available through the v0.2/v0.6 subsystems; they are documented in
`docs/architecture-v0.3.md` and `docs/architecture-v0.6.md`.
