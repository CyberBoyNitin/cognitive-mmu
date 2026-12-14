# Cognitive MMU — External Validation Package

This directory contains a reproducible validation study of Cognitive MMU v1.0.0.
It is **not** a new feature version. The goal is to discover what works, what
fails, and which claims are supported by measured evidence.

Directories:
- `IMPLEMENTATION_AUDIT.md`, `RESEARCH_QUESTIONS.md`, `DATASETS.md`, `BASELINES.md`, `METHODOLOGY.md`, `EXPERIMENTS.md`, `STATISTICAL_ANALYSIS.md`, `LIMITATIONS.md`
- `CONFIGS/` — experiment configs
- `scripts/` — one-command runners and aggregation/statistics tools
- `adapters/` — dataset, baseline and LLM adapters
- `RAW/` — immutable per-trial JSONL observations
- `RUNS/` — run manifests (git hash, versions, seeds, configs)
- `RESULTS/` — machine-readable aggregates
- `REPORTS/` — generated research report
- `plots/` — charts generated from recorded data

Run everything feasible here with:
`python research/external_validation/scripts/run_all.py`

Do not treat mock-adapter or simulated results as real inference-engine results.
