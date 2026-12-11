# v0.8 Benchmarks

Run `python -m app.main distributed benchmark` or
`python scripts/benchmark_distributed.py`.

Three modes use identical agents, namespaces and facts:

| Mode | Description |
|---|---|
| A `local_only` | each agent retrieves only its own memories |
| B `shared_no_coordination` | shared namespace, grants, but no conflict/sync handling |
| C `coordinated` | full v0.8 fabric with governance, sync and conflict resolution |

Measured per mode: retrieval success, unauthorized-read prevention, conflict detection, sync status, retrieval latency, coordination latency, event counts. Mode C additionally records conflict category and resolution.

Ablations disable governance, synchronization, conflict resolution or scheduling one at a time via configuration; governance/security invariants are never disabled by benchmark code. Results are reproducible via fixed dataset structure and temp stores.

Do not interpret higher retrieval counts as better: the benchmark reports unauthorized prevention and conflict preservation separately.
