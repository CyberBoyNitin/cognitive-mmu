# v0.8 Baseline Report

Environment: Python 3.14, CPU-only, SQLite, HEAD `ec57a61`.

## Regression baseline
- Test collection: **125 tests**.
- Last complete suite: **125 passed in 467.9 s** (v0.7 release).
- No known failing tests before v0.8 work.

## Adaptive benchmark baseline (measured during audit)

| Scenario | Metric | Value |
|---|---|---|
| A retrieval | recall@3 | 1.0 |
| A retrieval | MRR | 1.0 |
| A retrieval | avg latency | 48.8 ms |
| B predictive | useful prefetch ratio | 0.6 |
| D long horizon | completion rate | 0.75 |
| E resources | admitted plans | 4/5 |

## What is NOT in the baseline
No distributed agents, namespaces, shared memory, synchronization, cross-agent retrieval or conflict resolution existed. v0.8 therefore compares against a local-only baseline rather than an existing distributed implementation.

All numbers above are measured from the repository at `ec57a61`; none are estimated.
