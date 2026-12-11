# v0.9 Implementation Plan

All phases completed in this release unless marked otherwise.

1. [x] Audit and baseline (`V09_ARCHITECTURE_AUDIT.md`, `V09_BASELINE_REPORT.md`).
2. [x] Integrity schemas: `app/integrity/models.py`, SQLite tables.
3. [x] Evidence verification engine with five strategies.
4. [x] Trust classification state machine with recorded transitions.
5. [x] Temporal validity policies and drift detection.
6. [x] Revalidation scheduler.
7. [x] Trust-aware retrieval policies (strict/balanced/exploratory).
8. [x] Distributed verification preserving provenance and cross-agent claims.
9. [x] Quarantine/reject/restore and explainable inspector.
10. [x] Benchmarks, ablations, security and regression tests.
11. [x] Ten V09_*.md documents, README/config/CLI/API updates.

Design decision: verification assesses *evidence integrity and consistency*, never factual truth. A checksum proves artifact integrity, not correctness. LLM-assisted verification (if configured) is advisory and untrusted.
