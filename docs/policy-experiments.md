# Policy Experiments v0.7

`ExperimentEngine.compare_policies()` replays identical seeded workloads across
LRU, LFU, cost-aware, task-aware and hybrid policies. Each result reports mean
evictions and protected violations. Protected (pinned/in-flight) candidates are
never selected as victims; a nonzero violation count is a bug.

`ablation()` disables one or more adaptive components via configuration only
and runs the same feedback cycle, preserving governance and security. This
shows which mechanisms change measured behavior.

`python -m app.main cognitive policy-compare` and
`python -m app.main cognitive experiment-replay` expose these through the CLI.

Benchmarks A–E (`python -m app.main cognitive benchmark-run`) report retrieval
quality, predictive paging outcomes, cache comparisons, long-horizon task
completion and resource decisions separately. No claim of superiority is made
unless the measured results support it.
