# Architecture v0.3 — Execution-Aware KV Cache Virtualization

## Semantic memory vs execution memory

v0.1/v0.2 manage **semantic memory**: document pages, descriptors, embeddings,
page graph edges, derived memories and source provenance. v0.3 adds a separate
**execution memory** subsystem for KV tensors produced by a real or simulated
inference runtime.

A semantic page is not a KV-cache block. The same page text in a different
prefix, position, model or adapter produces different KV state. v0.3 therefore
keys caches by exact tokens, prefix history, positions and a compatibility
manifest — never by semantic similarity.

## Layers

| Layer | Semantic (v0.2) | Execution (v0.3) |
|---|---|---|
| L1 | active text pages, strict token budget | GPU-resident KV objects (mock tier on CPU) |
| L2 | hot/prefetched text pages | CPU DRAM offloaded KV objects |
| L3 | SQLite persistent pages | NVMe file-backed cache envelopes |

The GPU tier is explicitly simulated when no GPU is present. Byte accounting,
lifecycle transitions and transfer timings are real operations on local
storage; no hardware latency is invented.

## Components

- `KVCacheAddress` / `KVCacheHandle` — logical addresses `CMMU_KV_NNNNNN` and
  metadata. An address may correspond to several runtime-managed blocks; it is
  not a physically contiguous GPU block.
- `CacheManifest` — model, tokenizer, vocab, layer/head/dim, dtype, layout,
  RoPE, positions, adapter, runtime/backend version, parallelism, block size,
  namespace, session and prompt fingerprints.
- `CacheKeyBuilder` — canonical JSON + SHA-256 over exact token IDs, prefix
  history, position IDs, manifest fingerprint and namespace/tenant/session.
- `CacheRegistry` — address registration, materialization and page→cache
  provenance, persisted in SQLite.
- `CacheLifecycle` — validated state machine with references and pins.
- `CacheTransferEngine` — offload/restore with integrity checks, duplicate
  suppression and real byte/timing records.
- `CacheResidencyPolicy` / `CacheAdmissionController` — placement and
  predictive admission. Scores never bypass compatibility. Semantic page
  predictions from v0.2 are passed to `prefetch_caches()` at inference
  boundaries; only caches with validated exact materializations are restored.
- `KVCacheAdapter` — runtime boundary. Mock, Transformers, vLLM and LMCache
  implementations report capabilities explicitly.
- `CacheAwareRunner` — materializes exact prompts, looks up compatible caches,
  prefills on misses, and records cache hits/misses at safe boundaries.

## Safe boundaries

Context assembly and cache restoration happen before a model call or after it
returns. Prefetch workers are bounded and awaited at boundaries. Active
references and pins prevent eviction of caches used by a running task. A
runtime's own allocator is never bypassed; adapters use documented APIs only.

## Correctness rule

If compatibility cannot be proven, the system recomputes the prefill. No
cross-model KV reuse, arbitrary RoPE position transformation, or
semantic-page-KV concatenation is implemented or claimed.
