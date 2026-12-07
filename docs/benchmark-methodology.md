# Benchmark Methodology (v0.3)

Run: `python -m app.main kv benchmark` or `python scripts/benchmark_kv.py`.

Scenarios:

1. **exact_prefix** — repeated identical messages. Measures real cache hits,
   prefill tokens avoided, lookup latency and simulated prefill work. A cache
   hit is verified through `KV_CACHE_HIT` events and registry state.
2. **hierarchy** — GPU(mocked) → CPU → NVMe → CPU → GPU transfers with
   measured byte counts, durations, lifecycle states and integrity checks.
3. **semantic_materialization** — identical context hit; different session,
   changed system prefix and different manifest must miss.
4. **integrity** — partial file write, checksum/manifest validation, rejected
   restore, safe recompute, and position incompatibility.
5. **memory_pressure** — small CPU cache capacity, admission rejections and
   lowest-value eviction candidate selection.

Reports are JSON plus markdown. Every scenario runs in an isolated temporary
SQLite database and NVMe directory. Hardware/runtime versions are recorded
from the environment. No synthetic latency numbers are substituted for GPU
measurements; the mock GPU tier is labelled simulated.

Interpretation rules: fewer prefill tokens is a memory-efficiency result, not
a speed result. Compare end-to-end latency separately. Do not attribute
differences across different models or question sets to Cognitive MMU.
