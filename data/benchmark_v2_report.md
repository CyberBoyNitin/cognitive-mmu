# Cognitive MMU v0.2 — Predictive Benchmark Report

Generated: 2026-12-05T06:51:22
Methodology: Deterministic mock agents; no LLM calls. Metrics measured from runtime state. No speedups inferred from token counts.

These are deterministic mock-agent trajectories. Accuracy measures evidence delivery, not LLM reasoning. No speedup is claimed.

## A_predictive_page_retrieval

| mode | accuracy | predictions | prefetch used | demand faults | max L1 | task ms |
|---|---|---|---|---|---|---|
| conservative | 1.00 | 8 | 0 | 1 | 2298 | 1063.5 |
| conservative_graph | 1.00 | 8 | 0 | 1 | 2298 | 1027.6 |
| conservative_coaccess | 1.00 | 8 | 0 | 1 | 2298 | 1424.9 |

## B_long_horizon_codebase_investigation

| mode | accuracy | predictions | prefetch used | demand faults | max L1 | task ms |
|---|---|---|---|---|---|---|
| conservative | 1.00 | 4 | 0 | 2 | 2812 | 1167.0 |

## C_memory_thrashing

- adaptive=True: evictions=3, thrashing=0, hits=4
- adaptive=False: evictions=10, thrashing=4, hits=0

## D_retrieval_quality

- k=1: P=1.00, R=1.00, MRR=1.00, nDCG=1.00
- k=3: P=0.33, R=1.00, MRR=1.00, nDCG=1.00
- k=5: P=0.25, R=1.00, MRR=1.00, nDCG=1.00

## E_context_and_performance

| mode | accuracy | predictions | prefetch used | demand faults | max L1 | task ms |
|---|---|---|---|---|---|---|
| conservative | 1.00 | 0 | 0 | 0 | 0 | 0.0 |
