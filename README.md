# Cognitive MMU v0.9

## Memory Integrity, Evidence Verification & Self-Validation Engine

> **Current release: v0.9.** v0.1–v0.8 documentation follows below. See the
> `V09_*.md` files for architecture, integrity model, verification engine,
> trust policies, temporal validity, distributed verification, benchmarks,
> research notes, API reference and migration.

v0.9 adds active verification of stored memories before reuse: evidence
records, four verification strategies (plus optional advisory LLM), a trust
state machine, temporal validity policies, drift detection, revalidation
scheduling, trust-aware retrieval, quarantine/restore and an explainable
verification inspector. Semantic similarity never overrides verification
status, and a hash proves artifact integrity — not factual truth.

```powershell
python -m app.main integrity status
python -m app.main integrity verify MEMORY_ID
python -m app.main integrity inspect MEMORY_ID
python -m app.main integrity retrieve "jwt config"
python -m app.main integrity benchmark
```

API group: `/integrity/*`. Benchmarks compare standard semantic retrieval,
governed provenance and trust-aware verification with false-acceptance/false-
rejection metrics and ablations. No memory is deleted merely because it cannot
currently be verified.

---

# Cognitive MMU v0.8 documentation

## Distributed Cognitive Memory Fabric & Multi-Agent Memory Coordination

> **Current release: v0.8.** v0.1–v0.7 documentation follows below. See the
> `V08_*.md` files for the audit, architecture, protocol, security, consistency,
> benchmarks, research notes, API reference and migration guide.

v0.8 adds a **Distributed Memory Fabric**: independent agent-local namespaces,
explicitly shared team/project memory, a versioned registry with integrity
hashes, RBAC with default-private access, a typed memory-exchange protocol,
idempotent event logging, retryable synchronization, conflict detection and
five documented resolution policies, scope-aware distributed retrieval and a
resource-aware source scheduler.

```powershell
python -m app.main distributed status
python -m app.main distributed agents
python -m app.main distributed demo
python -m app.main distributed benchmark
```

API group: `/distributed/*`. The three-agent demo shows a research agent
publishing a verified finding, an architecture agent retrieving and updating
it, a testing agent detecting a conflicting/stale claim, policy-based
resolution, revocation, and an unauthorized private-memory request being denied.

No real network transport, CRDTs, multi-node database or LLM agents are used;
the fabric is a deterministic local implementation with measured events and
state. Security and governance from v0.4 remain enforced.

---

# Cognitive MMU v0.7 documentation

## Adaptive Cognitive Memory Optimization & Self-Tuning Runtime

> **Current release: v0.7.** v0.1–v0.6 documentation follows below. See
> `docs/adaptive-architecture.md`, `docs/policy-experiments.md` and
> `docs/migration-v0.6-to-v0.7.md`.

v0.7 adds an **Adaptive Memory Controller** that learns memory-management policy
from measured events: telemetry, explainable utility scores, adaptive retrieval
strategy selection, predictive paging feedback, comparable cache eviction
policies, resource-aware scheduling, versioned policy rollback and a decision
inspector. It never changes security rules, pinned memory or v0.3 KV-cache
compatibility checks.

```powershell
python -m app.main cognitive policy-status
python -m app.main cognitive policy-inspect DECISION_ID
python -m app.main cognitive policy-compare
python -m app.main cognitive memory-utility MEMORY_ID
python -m app.main cognitive telemetry-stats
python -m app.main cognitive benchmark-run
python -m app.main cognitive experiment-replay
python -m app.main cognitive policy-rollback VERSION
```

API: `/adaptive/status|retrieval|utility|feedback|experiments|telemetry|decisions/{id}|rollback|benchmark`.
Benchmarks A–E and ablation studies report measured retrieval, prediction,
cache, long-horizon and resource outcomes separately. Adaptive policies are
not claimed superior unless the measurements show it.

---

# Cognitive MMU v0.6 documentation

## Multimodal & Temporal Cognitive Memory

> **Current release: v0.6.** v0.1–v0.4 documentation follows below. See
> `docs/architecture-v0.6.md`, `docs/multimodal-lifecycle.md` and
> `docs/migration-v0.4-to-v0.6.md`.

v0.6 adds a **Multimodal Cognitive Memory Controller** that stores original
media as immutable assets and derives traceable **Evidence Units** for images,
audio, video, documents and structured records. It connects them through a
cross-modal graph, preserves distinct event/capture/ingestion/observation
timestamps, retrieves with hybrid lexical+temporal+graph signals, and produces
source-grounded answers that separate direct observation from transcripts,
document assertions and model inference.

```powershell
python -m app.main multimodal status
python -m app.main multimodal ingest ./media
python -m app.main multimodal assets
python -m app.main multimodal search "Find the event in the video"
python -m app.main multimodal search-video "device repair"
python -m app.main multimodal timeline ASSET_ID
python -m app.main multimodal evidence EVIDENCE_ID
python -m app.main multimodal benchmark
```

API: `/multimodal/ingest|assets|evidence|search/{kind}|graph|timeline|capabilities|statistics|events`.
The vertical-slice benchmark ingests a PDF, two photos, a video and audio,
then answers a cross-modal question with visible evidence roles. Media
extraction adapters are mock and labelled unverified; originals are always
recoverable. No real vision/speech model, universal embedding space or
hardware GPU timing is claimed.

---

# Cognitive MMU v0.4 documentation

## Governed Long-Term Memory & Cognitive State Management

> **Current release: v0.4.** v0.1–v0.3 documentation follows below. See
> `docs/architecture-v0.4.md`, `docs/governance-v0.4.md` and
> `docs/migration-v0.3-to-v0.4.md`.

v0.4 adds a **Cognitive Memory Controller** that coordinates working memory,
episodic memory, fact-level semantic memory, validated procedural memory and
the unchanged v0.3 execution-memory (KV cache) subsystem. Experiences are
recorded as immutable events, grouped into episodes, and only promoted to
durable knowledge through provenance, evidence, conflict, utility, scope,
governance and reversibility gates. Facts retain versions, scopes and temporal
intervals; contradictions are preserved rather than silently overwritten;
procedures require repeated validation; forgetting propagates through a
lineage graph; snapshots support eligible rollback.

```powershell
python -m app.main cognitive status
python -m app.main cognitive memory-health
python -m app.main memory events
python -m app.main memory consolidate
python -m app.main memory candidates
python -m app.main memory episodic
python -m app.main memory semantic
python -m app.main memory procedural
python -m app.main memory conflicts
python -m app.main memory lineage FCT_000001
python -m app.main memory snapshot
python -m app.main memory rollback SNP_000001
python -m app.main memory audit
python -m app.main memory benchmark
```

A local operator memory inspector is served at **`/inspector`** with all ten
required sections; every control calls a live endpoint.

New API groups: `/cognitive/events|state|health`, `/memory/consolidate`,
`/memory/consolidation/*`, `/memory/episodic|semantic|procedural`,
`/memory/validate|approve|reject|forget|archive|restore`, `/memory/conflicts`,
`/memory/lineage/{id}`, `/memory/snapshots`, `/memory/sessions`,
`/memory/governance/audit`. All v0.1–v0.3 endpoints remain.

Measured v0.4 benchmarks (`python -m app.main memory benchmark`): A–J load real
public datasets (LongMemEval-S, LoCoMo, MemoryAgentBench) and add a real
local LLM consolidation proposer (`google/flan-t5-small`) whose output remains
an untrusted proposal subject to all governance gates. Scenarios cover
cross-session recall, dialogue memory, test-time learning, consolidation
quality, contradiction handling, poisoning resistance, selective forgetting,
procedural validation, consolidation cost and measured LLM proposal tokens.
The suite records dataset sources, URLs and licenses. No model weights are
modified. GPU/vLLM/LMCache hardware paths remain unavailable on this host and
are reported as capability-detection-only rather than measured (install
attempted; no binary wheels exist for Windows/Python 3.14).

---

# Cognitive MMU v0.3 documentation

## Execution-Aware KV Cache Virtualization & Hierarchical Inference Memory

> **Current release: v0.3.** This README retains the v0.2 documentation below
> and adds the execution-memory layer. See `docs/architecture-v0.3.md` for the
> full design, `docs/compatibility-matrix.md` for what was actually tested,
> and `docs/migration-v0.2-to-v0.3.md` for upgrades.

### What v0.3 adds

v0.1 demand-paged semantic pages. v0.2 added predictive semantic paging and
adaptive caching. v0.3 adds a **separate execution-memory subsystem** for KV
cache state: virtual cache addresses (`CMMU_KV_NNNNNN`), strict compatibility
manifests, exact token/prefix/position cache keys, a validated cache
lifecycle, GPU(mocked)/CPU/NVMe tiers, integrity-checked atomic NVMe files,
bounded transfers, semantic-page→materialization provenance, cache-aware
prompt reuse, and a real Transformers in-process cache path.

Semantic memory and execution memory are never conflated: a page's text is
not a cache key, and a cache is only reused when the entire token prefix,
position range, model/tokenizer/adapter/runtime manifest and namespace match.
Unproven compatibility always falls back to prefill recomputation.

Quick start:

```powershell
python -m app.main kv status
python -m app.main kv capabilities
python -m app.main kv list
python -m app.main kv inspect CMMU_KV_000001
python -m app.main kv validate CMMU_KV_000001
python -m app.main kv offload CMMU_KV_000001 --tier cpu
python -m app.main kv restore CMMU_KV_000001 --tier gpu
python -m app.main kv benchmark
python scripts/validate_runtime.py
```

New API: `/kv/status`, `/kv/capabilities`, `/kv/cache`, `/kv/cache/{address}`,
`/kv/cache/{address}/manifest`, `/kv/cache/{address}/validate|offload|restore|invalidate`,
`/kv/transfers`, `/kv/statistics`, `/kv/events`, `/kv/benchmark`.

CPU offload also has a real runtime path: Transformers `DynamicCache.offload()`
is used by the adapter; `prefetch()` restoration requires a CUDA stream and is
not claimed on this CPU host. v0.2 semantic predictions now feed
`prefetch_caches()` at inference boundaries.

Measured mock-tier results (`data/kv_benchmark_results.json`): 3 exact-prefix
trials produced 2 verified cache hits and avoided 36 tokens of simulated
prefill; all four hierarchy transfers (GPU→CPU, CPU→GPU, CPU→NVMe, NVMe→CPU)
completed with real byte counts; identical contexts hit while different
sessions and changed prefixes missed; a partial NVMe write was rejected with
safe recompute; position mismatch returned `POSITION_INCOMPATIBLE`; under a
512-byte CPU quota, 6 admissions were rejected. The suite covers all A–F
categories (exact prefix/baseline, hierarchy, materialization, long horizon,
integrity, memory pressure) and records hardware/runtime metadata plus native
baseline availability. These are mock-tier measurements — no GPU speedup is
claimed.

Honest boundaries: no GPU was available, so the L1 KV tier is a labelled CPU
simulation with real byte accounting and real file-backed transfers; no GPU
latency is fabricated. Transformers reuse is in-process only (`sshleifer/tiny-gpt2`,
CPU). vLLM and LMCache adapters perform capability detection only. There is no
cross-model KV reuse, arbitrary RoPE transformation or zero-copy GPU claim.

---

# Cognitive MMU v0.2 documentation

## Predictive Semantic Paging & Adaptive Memory Management

Cognitive MMU is an experimental semantic virtual-memory subsystem for LLM
inference. It gives a model a small, strictly bounded active context while a
much larger corpus lives in SQLite-backed semantic pages. v0.1 implemented
OS-style demand paging (virtual addresses, page table, explicit page faults,
pinning, eviction, write-back). **v0.2 adds prediction, prefetching, a page
graph, hybrid retrieval, adaptive caching and session learning — without
removing or weakening v0.1.**

This is a working CPU-only Python prototype, not a RAG chatbot with a new name,
and not a presentation mock-up. Everything below runs locally with no mandatory
GPU, remote embedding API, or LLM provider.

---

## 1. What changed from v0.1

| v0.1 | v0.2 (additive) |
|---|---|
| Pages loaded only on explicit `[[FETCH_PAGE:...]]` | Predictive candidates + bounded speculative prefetch into L2, optional promotion into L1 |
| Static weighted eviction heuristic | Adaptive cache: admission decisions, probationary/protected/speculative tiers, usefulness, anti-thrashing cooldown |
| BM25 / optional dense retrieval | RRF hybrid retrieval, descriptor ranking, metadata filters, page-graph expansion, optional cross-encoder interface |
| Page table descriptors only | SQLite semantic page graph with provenance-bearing edges |
| Basic access counters | Persistent access history, prediction history, prefetch outcomes, co-access statistics, utility scores |
| No model memory search | `[[SEARCH_MEMORY:keywords]]` returns compact candidate descriptors |
| Single context assembly | Priority-aware L1 allocation with demand vs speculative token breakdown |
| Page faults logged | 15+ structured event types with session/task ids and latency breakdowns |
| v0.1 benchmarks | Five new predictive benchmarks plus mode filtering and a markdown report |

---

## 2. Architecture

```
  task -> planner (rule-based or optional LLM) -> task representation
                    |
                    v
  hybrid retrieval + page graph + access history + model intent
                    |
                    v
        PredictivePagingEngine  -> Prediction(score, signals, confidence)
                    |
                    v
        Prefetcher (deque + bounded async tasks, cancellable)
                    |
          speculative L2 ----> promote at safe boundary ----> L1
                    |
  model call -> control tokens -> SEARCH_MEMORY / FETCH_PAGE -> context rebuild
                    |
  adaptive cache + learning + provenance -> events, stats, derived memories
```

### Memory hierarchy

- **L1** — protected instructions, current goal, compact page table, recent
  conversation, demand pages and (only when capacity and score justify it)
  predicted pages. Strict 4,096-token default, 4 page slots. Priority classes:
  system 0, goal 1, pinned 2, demand 3, conversation 4, predicted 5,
  supporting 6. The allocation report shows actual tokens per class.
- **L2** — warm pages plus a separate speculative tier. Lifecycle states are
  derived from actual residency: `COLD`, `WARM`, `PREFETCHED`, `ACTIVE`,
  `PINNED`, `EVICTED`. There is one authoritative state per page.
- **L3** — SQLite. Original text is immutable; derived memories, page history,
  graph edges, access history and learning statistics live alongside it.

---

## 3. Predictive paging

### Signals

`PredictivePagingEngine` combines six normalized signals:

```
PredictionScore(p) =
    w_task     * TaskRelevance(p)
  + w_subgoal  * SubgoalRelevance(p)
  + w_graph    * GraphRelevance(p)
  + w_coaccess * CoAccessProbability(p)
  + w_recent   * RecentAccessSignal(p)
  + w_intent   * ModelIntentSignal(p)
```

Defaults: 1.5 / 1.2 / 0.8 / 0.8 / 0.4 / 0.6. Scores are normalized before
combination and divided by the sum of *available* weights. Missing signals are
recorded in `missing_signals` and contribute nothing — co-access returns
`None` until the configured minimum observations (`2`) exist. The result is a
**ranking score, not a calibrated probability**; `to_dict()` explicitly reports
`calibrated_probability: false`. Every prediction stores its contributing
signals, reason, predicted subgoal, task/session ids and timestamp.

Task decomposition is rule-based by default (conjunction/punctuation splitting
into information requirements). An optional `LLMTaskPlanner` can call a model
and falls back to rules on any failure; planners never invent source content.

### Prefetch modes

| Mode | Behaviour |
|---|---|
| `disabled` | v0.1 demand paging only; no predictions or prefetches |
| `conservative` (default) | Up to `MAX_PREFETCH_PAGES=2` high-score pages into L2; promotion to L1 only at `score >= threshold + 0.20` |
| `aggressive` | Up to `2 × MAX_PREFETCH_PAGES` candidates, lower promotion bar |

The queue is bounded, tasks are per inference boundary, and `drain()` waits
before context assembly. `cancel_prefetch(task_id)` handles stale task versions.
Speculative pages never evict pinned, leased or demanded pages, and a
`MAX_SPECULATIVE_L1_TOKENS` cap prevents consuming the whole context. Failed
prefetches are logged and the task continues with ordinary demand faults.

### Control protocol

The v0.1 fetch token still works: `[[FETCH_PAGE:PAGE_000004]]`.
v0.2 adds: `[[SEARCH_MEMORY:authentication database connection]]`. The search
returns descriptors only; the model then requests full pages explicitly.

---

## 4. Semantic Page Graph

Edges: `REFERENCES`, `DEPENDS_ON`, `SAME_DOCUMENT`, `SAME_ENTITY`,
`RELATED_TOPIC`, `CO_ACCESSED`, `PRECEDES`, `DERIVED_FROM`. Each edge stores
source, target, type, score, evidence, origin, verified flag and timestamp.
Origins include document structure, explicit metadata, entity extraction, code
references, access history and model suggestions (unverified by default).
Operations: `add_relationship`, `remove_relationship`, `get_related_pages`,
`get_page_neighbors`, `get_dependency_chain` (cycle-safe), `get_graph_statistics`.
SQLite tables, no graph database dependency. Graph neighbors participate in
retrieval fusion and prediction.

---

## 5. Hybrid retrieval v2

Pipeline: query normalization → BM25 → optional dense vectors → descriptor
ranking → metadata filters → graph expansion → Reciprocal Rank Fusion
(`1/(60+rank)`) → optional cross-encoder reranking → deduplication.

`HybridRetrievalV2` exposes `hybrid_search`, `retrieve_by_subgoal`,
`retrieve_with_graph_expansion` and `rerank_candidates`. Every result states
its `reason` (which ranked lists contributed), method, residency and provenance.
Results are descriptors, never content. Embeddings and cross-encoder remain
optional; without them the system is fully functional on lexical + graph signals.

---

## 6. Adaptive cache & learning

`AdaptiveCache` scores recency, frequency, task relevance, historical utility,
prefetch usefulness, graph relationship, reload cost and importance. It decides
cache admission into probationary, protected and speculative tiers, promotes
and demotes pages, and selects eviction candidates by lowest value. Pin status
and in-flight leases are hard exclusions.

Anti-thrashing tracks repeated load/evict cycles and oscillating page sets;
after a configurable threshold it raises `MEMORY_THRASHING_DETECTED`, starts a
cooldown during which speculative admission is rejected, and prioritizes
demanded pages. Cooldown and window are configurable.

`MemoryLearningEngine` records page accesses, predictions, prefetch outcomes
(requested / completed / used / evicted-before-use / wasted / time-to-use),
co-access pairs and retrieval usage. `calculate_page_utility` combines observed
accesses, successful predictions, derived memories, co-access and importance.
A quiet session never marks a page useless. `reset_learning()` clears learned
statistics without touching documents. No neural training or fine-tuning.

---

## 7. Attention observer (experimental)

`app/inference/attention_observer.py` is optional and off by default. It reports
`attention_available`, `attention_backend`, `attention_layers_observed`,
`attention_heads_observed` and `observation_method`. The HuggingFace adapter
only emits signals when a real model is attached, the backend returns attention
tensors, and descriptor token spans are known. It aggregates self-attention
mass over descriptor spans against a normalizing baseline. There is **no
universal attention threshold**, and attention is never the sole page-load
trigger. If unsupported, `observe()` returns an empty list and the whole system
runs normally. No attention measurements are fabricated.

---

## 8. Observability, provenance and context

Event types include `PAGE_PREDICTED`, `PREFETCH_SCHEDULED/STARTED/COMPLETED/
CANCELLED/USED/WASTED`, `PAGE_DEMANDED`, `PAGE_PROMOTED/DEMOTED`,
`CACHE_ADMITTED/REJECTED/EVICTED`, `MEMORY_THRASHING_DETECTED` and
`ATTENTION_SIGNAL_RECORDED`, plus all v0.1 events. Each carries timestamp,
session id, task id, page id, scores, source/destination, trigger and outcome.
`get_memory_state()` exposes prediction, prefetch, cache, learning, graph and
attention aggregates. Latencies are reported separately for model, retrieval,
prefetch and total.

Every loaded page retains `PageEvidence` (page/document/index, reason demand or
prefetch, timestamp, source version, session/task, prediction id).
`get_source_pages`, `get_evidence_for_answer` and `get_memory_lineage` support
source-grounded answers (`CMMU_SOURCE_GROUNDED_ANSWERS=true` or per-call
`source_grounded=True`). Derived conclusions are separate records; originals
are never rewritten.

Context assembly reports real token counts:

```
L1 TOKEN ALLOCATION
  System: 209
  User goal: 24
  Page table: 500
  Demand pages: 1995
  Predicted pages: 0
  Recent history: 132
  Other metadata: 74
  Output reserve: 0
  Total: 2894 / 4096
```

---

## 9. Installation and configuration

Python 3.11+ (tested on 3.14):

```powershell
cd cognitive-mmu
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
pip install -e ".[api]"           # multipart uploads
pip install -e ".[embeddings]"    # optional dense retrieval / reranking
pip install -e ".[pdf]"           # optional PDF ingestion
```

Copy `.env.example` to `.env` and export variables in your shell (the code
reads `os.environ`). All v0.1 variable names still work; v0.2 names are listed
in `.env.example`. All values are validated at startup. `PREDICTION_THRESHOLD`
is an engineering parameter, not a universal constant.

---

## 10. CLI and API

```powershell
python -m app.main ingest ./data/documents
python -m app.main chat "Explain the authentication architecture."
python -m app.main memory                         # full status
python -m app.main memory predict "Investigate authentication failures"
python -m app.main memory prefetch PAGE_000004
python -m app.main memory graph PAGE_000004
python -m app.main memory graph                    # graph statistics
python -m app.main memory stats                    # cache/prefetch/learning/attention
python -m app.main benchmark --mode demand
python -m app.main benchmark --mode conservative
python -m app.main benchmark --mode aggressive
python -m app.main serve --host 127.0.0.1
```

All v0.1 API endpoints are preserved. New endpoints:
`POST /memory/predict`, `POST /memory/prefetch/{page_id}`,
`GET /memory/prefetch/queue`, `GET /memory/predictions`,
`GET /memory/graph/{page_id}`, `GET /memory/graph/statistics`,
`GET /memory/cache/statistics`, `GET /memory/learning/statistics`,
`GET /memory/attention/capabilities`, `GET /memory/events`.

---

## 11. Benchmarks and actual results

```powershell
python -m app.main benchmark --out data/benchmark_results.json
python scripts/run_benchmark.py --mode conservative
```

Five v0.2 benchmarks run alongside the three v0.1 benchmarks:
(A) predictive page retrieval across five modes, (B) long-horizon codebase
investigation, (C) memory thrashing with adaptive vs legacy cache,
(D) retrieval quality with ground truth (P@K, R@K, MRR, nDCG), (E) context and
performance with repeated trials and variability. Output is machine-readable
JSON (`data/benchmark_results.json`) plus a human-readable
`data/benchmark_v2_report.md`.

Selected measurements from the committed run (deterministic mock agents;
accuracy = evidence delivery, **not** LLM reasoning):

| Benchmark | Mode | Accuracy | Demand faults | Max L1 tokens |
|---|---|---|---|---|
| A multi-hop | demand | 1.00 | 4 | 2,894 |
| A multi-hop | conservative | 1.00 | 1 | 2,298 |
| A multi-hop | aggressive | 1.00 | 0 | 2,752 |
| B codebase | demand | 0.00 | 5 | 2,929 |
| B codebase | conservative | 1.00 | 2 | 2,812 |
| B codebase | aggressive | 1.00 | 0 | 2,737 |

Thrashing workload: adaptive cache produced **3 evictions / 0 detected
thrashing events**, legacy cache produced **10 evictions / 4 thrashing events**
with cooldown active — source pages remained intact in both. Retrieval ground
truth: P@1 = 1.00, R@5 = 1.00, MRR = 1.00, nDCG@5 = 1.00.

**No speedup is claimed.** In several trials predictive modes used fewer demand
faults but *more* wall-clock time because prediction and prefetching cost time.
Latency, token counts and accuracy are reported separately in the JSON, with
trial variability. Attention signals were unavailable, so no attention
comparison result is claimed. Full-context baselines remain in the v0.1 section
of the same JSON.

---

## 12. Testing

```powershell
python -m pytest -q
```

164 tests pass: all 39 v0.1 tests, v0.2 tests for prediction ranking and
missing signals, deterministic order and stale cancellation; prefetch
admission, duplicates, capacity, demand priority, failure recovery and
cancellation; page graph validity, provenance, expansion and cycles; adaptive
cache admission, promotion/demotion, pin/lease protection, speculative release,
thrashing and cooldown; inference backward compatibility, memory search,
predictive paging without attention, attention fallback, safe boundaries and
budget enforcement; benchmark execution, ground truth and reproducibility;
API v2 endpoints and configuration validation, plus v0.3 tests for virtual
addresses, manifests, compatibility verdicts, cache keys, integrity envelopes,
hierarchical transfers, duplicate suppression, pins/references, admission
policies, exact-prefix hits, isolation misses, Transformers in-process reuse,
runtime capability detection, API/CLI endpoints and real benchmark output,
plus v0.4 tests for event ledger integrity, episode construction, provenance,
procedural validation, governed consolidation, poisoning quarantine, temporal
conflicts, deletion propagation, lineage, snapshots/rollback, sessions,
multi-agent permissions, evidence-aware retrieval and the A–J memory benchmark,
plus v0.6 tests for asset dedup/verification/deletion, image/audio/video/document
evidence, cross-modal graph and security, evidence-role separation, context
budget, grounded answers, API endpoints and the vertical-slice benchmark,
plus v0.7 tests for telemetry sanitization, explainable utility, adaptive
retrieval/prediction learning, comparable cache policies, scheduler limits,
feedback versioning/rollback, decision explanations, API endpoints, benchmarks
and ablations, plus v0.8 tests for two-agent sharing, three-agent collaboration,
private isolation, unauthorized/revoked rejection, optimistic concurrency,
conflict preservation/resolution, idempotent events, sync recovery, REST API
and reproducible multi-agent benchmarks, plus v0.9 tests for evidence
verification, missing/invalid evidence, trust transitions, temporal expiry,
drift, quarantine/restore, trust-aware retrieval, unauthorized verification
changes, revalidation, API endpoints and measured integrity benchmarks, plus
v1.0 tests for config validation, async/sync lifecycle, unified CRUD,
verification/trust integration, migration, reference-agent persistence,
examples, API, observability and the reproducible release benchmark.

---

## 13. Known limitations

- Mock agents follow deterministic clue patterns. They measure memory
  mechanics, not reasoning quality. Real-model evaluations are left to future
  work with matched questions and configurations.
- Prediction scores are uncalibrated heuristics. Default weights are a baseline,
  not an optimum. Threshold `0.70` has no universal meaning.
- Co-access relationships require repeated observations; a single session does
  not establish one.
- Attention observation is a research adapter only. Decoder self-attention is
  not cross-attention over a page table; magnitude does not prove relevance.
- L2/speculative residency is in-memory and resets on restart; L3 is authoritative.
- Prefetching can be slower than demand paging for short tasks (measured above).
- Packing is greedy at line boundaries, so pages are ≤512 tokens but often
  slightly below.
- No KV-cache swapping, attention-triggered faults, RoPE-independent reuse,
  distributed memory, multi-tenancy or neural fine-tuning in v0.2.

## 14. Roadmap (v0.3+)

Calibrated prediction probabilities, real-LLM attention studies when backends
expose tensors, learned cache weights from benchmark traces, streaming
generation boundaries with provider tool calls, GPU/KV-aware backends behind
the existing memory-manager interface.

See `UPGRADE.md` for the v0.1 → v0.2 migration notes and database changes.
