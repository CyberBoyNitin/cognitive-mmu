# Benchmarks

Reproducible commands:

```powershell
python -m app.main runtime benchmark
python -m app.main integrity benchmark
python -m app.main distributed benchmark
python -m app.main benchmark      # v0.1-v0.3 suites
```

`runtime benchmark` compares basic lexical retrieval, deterministic v1 runtime
and adaptive v1 runtime on identical synthetic queries with fixed seed 42,
reporting accuracy, latency, context tokens and unified memory counts. Results
are JSON + markdown. Do not claim one mode is faster without its measured row.
