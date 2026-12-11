# v0.9 Benchmarks

Run `python -m app.main integrity benchmark` or
`python scripts/benchmark_integrity.py`.

Deterministic dataset: 3 correct memories with valid evidence, 1 outdated
memory with past `valid_until`, 1 contradictory claim, 1 unsupported claim.

Modes: standard semantic (lexical), governed provenance (v0.4-style status),
and trust-aware (active verification + temporal/drift + strict retrieval).
Metrics: retrieval precision, false acceptance rate, false rejection rate,
outdated/contradiction detection, verification latency, trust-state
distribution. Ablations disable verification, temporal, drift or quarantine
individually. No result is claimed without measurement.
