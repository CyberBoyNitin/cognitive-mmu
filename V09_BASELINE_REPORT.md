# v0.9 Baseline Report

Environment: Python 3.14, CPU-only, SQLite, HEAD `285d222`.

- Tests: **136 collected**, last complete run **136 passed in 658.4 s**.
- Distributed benchmark: local-only retrieval success false; shared/coordinated true; coordinated detected `CONTRADICTORY_FACT`; retrieval latency 25.7–30.8 ms.
- Existing integrity features: checksums for assets/KV/distributed memories; v0.4 evidence status and governance trust levels; v0.4/v0.8 conflict detection; v0.7 telemetry.
- Not present before v0.9: active verification, trust state machine, temporal validity engine, drift detection, revalidation scheduler, trust-aware retrieval, quarantine/restore, verification inspector.

No fabricated values; all figures from measured runs at `285d222`.
