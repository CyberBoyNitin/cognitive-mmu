# Upgrading from Cognitive MMU v0.1 to v0.2

v0.2 is **additive**. Existing documents, pages, derived memories, eviction
events and protected settings are preserved. No source text is rewritten.

## 1. Environment

- Existing `CMMU_*` v0.1 variables continue to work.
- New variables have safe defaults; `PREFETCH_MODE` defaults to `conservative`.
- To reproduce v0.1 behaviour exactly, set `PREFETCH_MODE=disabled`. This
  disables predictions and prefetches; explicit `[[FETCH_PAGE:...]]` faults,
  eviction and context budgeting behave as before.
- Bare names from the v0.2 spec (`MAX_L1_TOKENS`, `PREFETCH_MODE`,
  `PREDICTION_THRESHOLD`, `ENABLE_PAGE_GRAPH`, …) are accepted as aliases.
  `CMMU_*` forms take precedence when both are set.
- All values are validated at startup; an invalid mode or threshold raises
  `ValueError` instead of silently falling back.

## 2. Database migration

`PageStore.__init__` now executes an additional `CREATE TABLE IF NOT EXISTS`
schema. Opening an existing v0.1 database upgrades it in place. New tables:

| Table | Purpose |
|---|---|
| `page_relationships` | Semantic page graph edges with score, evidence, origin, verified flag |
| `access_history` | Page accesses with session/task ids |
| `predictions` | Prediction score, signals, subgoal, outcome |
| `prefetch_outcomes` | Requested/completed/used/wasted and latency |
| `coaccess` | Pairwise co-access counts |
| `page_evidence` | Retrieval reason, source version, provenance |
| `learning_counters` | Aggregate learning statistics |

No v0.1 table or column was removed or renamed. Nothing in L3 is deleted on
eviction (still true in v0.2). `reset_learning()` truncates only the new
learning/history tables; it never touches `documents`, `pages`,
`derived_memories` or `page_history`.

On first open, v0.2 rebuilds structural/entity graph edges from existing pages.
These derived edges are deterministic and idempotent (primary key prevents
duplicates). Model-generated edges remain unverified.

## 3. API and CLI compatibility

- All v0.1 endpoints remain at the same paths with the same response fields.
  `InferenceResult` gained optional fields (`predictions`, `prefetch_statistics`,
  `latency_breakdown_ms`, `context_allocation`, `source_pages`, …); existing
  fields are unchanged.
- `python -m app.main memory` still prints the status report. It now has
  optional actions: `predict`, `prefetch`, `graph`, `stats`.
- `python -m app.main benchmark` still works; `--mode` selects a paging mode.
  Results JSON keeps the v0.1 `benchmarks` array and adds
  `predictive_benchmarks` plus a markdown report.

## 4. Behavioural changes to expect

- With prefetching enabled, pages may already be resident when the model emits
  a fetch token. Those requests resolve as `already_loaded` and are counted as
  cache hits, not new loads. Set `PREFETCH_MODE=disabled` for strict v0.1 traces.
- Speculative pages live in a separate L2 tier and are reclaimed at task end if
  never used. A strong prediction may be promoted to L1 at a generation
  boundary; it can still be demoted if unused.
- Adaptive cache protection can reduce evictions compared with v0.1's static
  heuristic. Use `ENABLE_ADAPTIVE_CACHE=false` to compare with the original
  policy while keeping prediction enabled.
- The prompt now also documents `[[SEARCH_MEMORY:...]]`. Retrieved search
  results are descriptors only and require an explicit fetch for content.
- Token accounting now distinguishes demand and predicted pages; totals are
  still strict and protected sections are never silently dropped.

## 5. Rollback

Set `PREFETCH_MODE=disabled`, `ENABLE_ADAPTIVE_CACHE=false`,
`ENABLE_PAGE_GRAPH=false` and `ENABLE_MEMORY_EVENTS` as desired. The v0.1
request/response shapes and page-fault orchestration remain available. The
extra SQLite tables are inert when their subsystems are disabled.
