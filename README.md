# Cognitive MMU v0.1

**Semantic Virtual Memory for LLM Inference**

Cognitive MMU (CMMU) is an experimental memory-management layer that lets an LLM
work with a knowledge corpus much larger than its context window. It borrows the
mechanics of an operating-system MMU — virtual addresses, page tables, page
faults, residency, pinning, eviction, and dirty-page write-back — and applies
them to *text-level semantic pages*.

This is a working research prototype, not a presentation mock-up. The memory
hierarchy, inference orchestration, API, CLI, tests, and benchmarks are real
Python code that runs on a CPU with no GPU and no mandatory external services.

---

## 1. What v0.1 does and does not do

The central experiment:

1. Ingest a corpus substantially larger than the configured 4,096-token L1 budget.
2. Split it into 512-token semantic pages with stable ids and virtual addresses.
3. Give the model only a compact active context plus a *descriptor* page table.
4. Let the model explicitly request a page with `[[FETCH_PAGE:PAGE_000004]]`.
5. Intercept that control token in the inference loop, load the page into L1
   (evicting an eligible page if needed), rebuild the context, and issue a
   **new model call** with the updated context.
6. Solve multi-hop questions that require several page fetches.

**Explicitly out of scope for v0.1:** GPU KV-cache swapping, zero-latency context
switching, position-independent / RoPE-independent KV reuse, hidden-state or
attention-triggered faults, attention-based prefetching, transformer forward
hooks, distributed GPU memory, and multi-tenant production infrastructure.
Fetching a page is a new generation request; it does **not** resume a previous
generation with an unchanged KV cache. There are no simulated attention scores:
eviction uses a documented heuristic.

---

## 2. Architecture

```
                         ┌──────────────────────────────────────┐
   model output ────────▶ │ InferenceLoop (control-token parser) │
                         └───────────────┬──────────────────────┘
                                         │ [[FETCH_PAGE:PAGE_nnnnnn]]
                                         ▼
   ┌───────────────────────────────────────────────────────────────────┐
   │ SemanticMemoryManager                                             │
   │  • page faults  • residency  • pinning  • eviction  • write-back  │
   └───────┬────────────────┬────────────────┬────────────────────────┘
           │                │                │
      L1 active        L2 hot cache      L3 persistent (SQLite)
      4 slots x 512     in-memory        original text + descriptors
      strict budget     LRU-ish          embeddings + derived memories
           │                │                │
           └──── SemanticPageTable (VA -> page metadata) ────┘
```

### Modules

| Layer | Modules | Responsibility |
|---|---|---|
| Core | `core/config.py`, `core/tokenizer.py`, `core/context_manager.py`, `core/exceptions.py` | Configuration, token counting, strict L1 assembly, typed errors |
| Memory | `memory/page.py`, `page_allocator.py`, `page_table.py`, `page_store.py`, `memory_manager.py`, `retrieval.py`, `eviction.py`, `memory_protection.py`, `writeback.py` | Pages, allocation, address translation, persistence, faults, retrieval, eviction, protection, provenance |
| Inference | `inference/model_interface.py`, `openai_compatible.py`, `mock_model.py`, `prompt_builder.py`, `inference_loop.py` | Model-independent chat, deterministic mock, control protocol, orchestration |
| Evaluation | `evaluation/synthetic_dataset.py`, `benchmark.py`, `metrics.py` | Reproducible corpora, three benchmarks, metric helpers |
| Interface | `api/routes.py`, `main.py`, `scripts/run_benchmark.py` | FastAPI endpoints, CLI, benchmark runner |

### Memory layers

- **L1 — active working context.** Protected instructions, current goal, recent
  conversation, compact page table, and loaded pages. The budget is enforced by
  `ContextManager`; it is never silently exceeded. If protected instructions,
  the goal, and the minimum page table cannot fit, assembly raises
  `ContextBudgetExceeded` instead of dropping protected content.
- **L2 — hot semantic memory.** In-memory cache of recently evicted pages with
  metadata, access counts and timestamps. It is a cache only: eviction from L2
  is harmless because L3 is authoritative.
- **L3 — persistent storage.** SQLite. The original page text is immutable and
  is never deleted on eviction. Derived conclusions are stored as separate
  records that link back to their source pages.

### Pages and virtual addresses

Each ingested page has a stable `PAGE_NNNNNN` id and `VA_NNNNNN` virtual address,
a document reference, index, raw text, compact descriptor (8–12 tokens), exact
token count, optional embedding, timestamps, access stats, pin/dirty flags,
version, and metadata. Text is normalized (line endings, trailing whitespace,
blank-line runs) without destroying code structure, then greedily packed at
line → word → character granularity so each page is at most 512 tokens. The
descriptor is an index only; the original text remains the source of truth.

### Page-fault protocol

With no external model configured, `MODEL_NAME=mock` uses a deterministic
offline agent that searches descriptors, emits a real fetch token, and quotes
only from pages that were actually loaded. It is a transparent harness for the
memory machinery, not a reasoning model.

The model sees this instruction in its system context:

> When you need a page that is not active, emit exactly one control token on its
> own line: `[[FETCH_PAGE:PAGE_XXXXXX]]`. Do not invent page ids or page contents.

`InferenceLoop` parses the token with a strict regex, strips it from user-facing
output, validates the id, checks the page table, and calls
`SemanticMemoryManager.fetch_page()`. It handles invalid ids, missing pages,
duplicate requests, already-loaded pages, malformed control sequences, page-fault
limits (`CMMU_MAX_PAGE_FAULTS`), round limits, memory exhaustion, and protected
dependencies (pages fetched in the current call cannot be evicted until the call
ends).

After each fault, a short `PAGE_FAULT_RESULT` message is fed back to the model
and the context is rebuilt from scratch.

### Eviction heuristic

Pinned pages, protected pages, and current-call dependencies are never candidates.

```
EvictionPriority(p) =
      w_recency    * (1 - exp(-age / tau))
    + w_frequency  * (1 / (1 + log(1 + access_count)))
    + w_relevance  * (1 - min(1, descriptor_overlap_with_task))
    + w_importance * (1 - clamp(metadata['importance'], 0, 1))
```

Higher priority is evicted first; ties break on `(page_index, page_id)`. Default
weights: recency 1.0, frequency 1.0, relevance 1.5, importance 1.0, tau 120 s.
Every eviction is logged with the score, score components, previous residency,
reason, and timestamp.

### Protection and write-back

`MemoryProtection` keeps digest-protected copies of the system instructions and
current goal, and tracks pinned page ids. If pinned pages exceed the L1 slot
capacity, `pin_page()` raises a descriptive `MemoryCapacityError` and does not
change state. Retrieved documents are framed as untrusted data; instruction-like
phrases inside them are flagged as diagnostics but never given authority.

`WriteBackManager` never rewrites source text. Conclusions are saved as
`DER_NNNNNN` records with source page ids, a status (`verified`, `unverified`,
`model_generated`), a version, and a timestamp. Optionally a descriptor may be
updated; that change is recorded in `page_history` and the page is marked dirty.

### Retrieval

`BM25Index` is a self-contained lexical retriever and the default; it needs no
API credentials or external service. Dense embeddings are optional via
`sentence-transformers/all-MiniLM-L6-v2`; if the package or model is unavailable,
the engine silently stays on lexical retrieval. Retrieval results contain page
id, descriptor, score, method, residency, and document id — **never** page text.
The agent must issue a page fault to obtain content.

---

## 3. Installation

Python 3.11+ (tested on 3.14):

```powershell
cd cognitive-mmu
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
pip install -e ".[api]"        # for multipart file uploads
pip install -e ".[embeddings]" # optional dense retrieval
pip install -e ".[pdf]"        # optional PDF ingestion
```

Core dependencies: FastAPI, Pydantic, uvicorn, httpx, tiktoken, pytest.
No GPU is required for anything in v0.1.

---

## 4. Configuration

Copy `.env.example` to `.env` and export variables in your shell (the code reads
`os.environ`; it does not auto-load `.env` files). Important settings:

| Variable | Default | Meaning |
|---|---|---|
| `CMMU_MAX_L1_TOKENS` | 4096 | Hard L1 token budget |
| `CMMU_PAGE_SIZE` | 512 | Maximum tokens per semantic page |
| `CMMU_MAX_ACTIVE_PAGE_SLOTS` | 4 | L1 page slots |
| `CMMU_MAX_L2_PAGES` | 64 | L2 cache size |
| `CMMU_PAGE_TABLE_TOKENS` | 512 | Page-table rendering budget |
| `CMMU_TOKENIZER` | auto | `auto`/`tiktoken` (exact) or `whitespace` (approximate) |
| `CMMU_DB_PATH` | `data/cognitive_mmu.db` | SQLite database |
| `CMMU_DOCUMENTS_DIR` | `data/documents` | Allowed ingestion directory for API paths |
| `CMMU_EMBEDDINGS_ENABLED` | false | Enable optional dense vectors |
| `CMMU_MAX_PAGE_FAULTS` | 12 | Per-inference fault limit |
| `CMMU_MAX_INFERENCE_ROUNDS` | 12 | Per-inference round limit |
| `MODEL_NAME` | mock | `mock` for offline runs, or an OpenAI-compatible model name |
| `MODEL_BASE_URL` | `http://127.0.0.1:8000/v1` | Compatible provider endpoint |
| `MODEL_API_KEY` | empty | Never hard-coded; read from environment |

Every context report states whether token counts are exact (`tiktoken`) or
approximate (whitespace fallback).

---

## 5. Running locally

```powershell
# Ingest a file or a whole directory
python -m app.main ingest ./data/documents

# Run a task (offline mock model unless MODEL_NAME is configured)
python -m app.main chat "Explain the authentication architecture."

# Inspect real runtime state
python -m app.main memory

# Start the API on 127.0.0.1:8000
python -m app.main serve

# Run benchmarks
python -m app.main benchmark --out data/benchmark_results.json
# or
python scripts/run_benchmark.py --out data/benchmark_results.json
```

### API endpoints

`POST /documents/ingest` (multipart file or `{"path": "..."}` restricted to
`CMMU_DOCUMENTS_DIR`), `GET /documents`, `GET /memory/pages`,
`GET /memory/state`, `GET /memory/page/{page_id}`, `POST /memory/search`,
`POST /memory/fetch/{page_id}`, `POST /memory/pin/{page_id}`,
`POST /memory/unpin/{page_id}`, `POST /chat`, `GET /memory/events`,
`GET /health`.

The server binds to `127.0.0.1` by default; pass `--host` to change it.
Arbitrary filesystem paths through the API are rejected.

---

## 6. Observability

Every page fault logs a structured event with requested page, source residency,
destination, slot, evicted page, status, reason, and duration. Every eviction
logs the score and score components. Every context assembly reports total,
system, goal, page-table, active-page, conversation, and remaining tokens.

Example `python -m app.main memory` output (values read from runtime state):

```
COGNITIVE MMU STATUS

L1 WORKING CONTEXT
  Capacity: 4096 tokens
  Used: 2855 tokens
  Available: 1241 tokens

ACTIVE PAGES
  PAGE_000001
  PAGE_000003
  PAGE_000005
  PAGE_000007

L2 HOT MEMORY
  Cached pages: 0

L3 PERSISTENT STORAGE
  Total documents: 16
  Total pages: 16
  Total source tokens: 6,451

PAGE FAULTS
  Total: 4
  Successful: 4
  Failed: 0

EVICTIONS
  Total: 0
```

Events are also queryable through `GET /memory/events?event_type=page_fault`.

---

## 7. Tests

```powershell
python -m pytest -q
```

39 tests cover: page sizing and stable ids, descriptors, ingestion formats,
page-table mappings and compact rendering, BM25 retrieval without embeddings,
graceful embedding fallback, L3→L1 loads, explicit fault interception, invalid
and missing ids, budget enforcement, overflow reporting, pinning and capacity
errors, eviction (including dependencies and deterministic ties), source
recoverability after eviction, dirty-page write-back and derived provenance,
mock-model end-to-end inference, fault-loop limits, API endpoints, and real
benchmark measurements.

---

## 8. Benchmarks and honest claims

`python -m app.main benchmark` runs three synthetic benchmarks and writes JSON:

- **A — Multi-hop memory retrieval.** Four linked clues in separate documents
  plus noise. A deterministic mock agent follows the chain using retrieval and
  page faults. Measures answer-accuracy markers, retrieval precision/recall,
  corpus tokens, L1 tokens per call, fault success rate, evictions, latencies.
- **B — Context budget stress.** Corpus larger than L1; verifies full corpus in
  L3, L1 within budget, real fault loading, and source content unchanged after
  eviction.
- **C — Long-horizon constraint retention.** Pinned page and digest-protected
  instructions across multiple turns; verifies mechanical retention only.

Baselines report the full-corpus token count (and whether it fits) and the
token count/assembly latency of injecting top-4 retrieved pages directly.
No LLM calls are made in baselines or in the mock trajectories, so **no
speedup is claimed**. Answer accuracy measures whether the orchestration put the
right evidence into context, not the reasoning quality of a real model.
All numbers in `data/benchmark_results.json` come from runtime measurement.

To run the same tasks against a real model, set `MODEL_NAME`, `MODEL_BASE_URL`,
and `MODEL_API_KEY` and supply a model-side agent that emits the control token.
The orchestration layer is unchanged.

---

## 9. Known limitations

- The deterministic mock agent follows a fixed clue-extraction pattern; it is a
  harness for memory mechanics, not an AI reasoning benchmark.
- Packing is greedy at line boundaries, so pages are at most 512 tokens but are
  usually slightly below it. This preserves code/document structure.
- L2 residency is in-memory only and resets to L3 on restart; L3 is authoritative.
- Embeddings are computed at ingestion time only; changing the embedding model
  requires re-ingestion.
- Token counts are exact only when tiktoken can load the configured encoding;
  otherwise the whitespace approximation is reported.
- `MODEL_NAME` pointing at a real provider requires a model that actually emits
  the documented control token; the bundled default is the honest offline mock.
- PDF ingestion requires the optional `pypdf` dependency.

## 10. Roadmap (v0.2+)

- Attention-informed eviction and prefetching with real model hooks.
- GPU-level KV-cache page swapping and position-independent KV reuse.
- Streaming/interruptible generation boundaries with provider-native tool calls.
- Multi-tenant namespaces, access control, and richer derived-memory graphs.
- Real-LLM benchmark suites with matched model configurations and latency
  measurements.
