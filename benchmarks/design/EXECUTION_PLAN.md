# Benchmark Execution Plan

## Files in this design
`RESEARCH_QUESTIONS.md`, `BASELINE_MATRIX.md`, `DATASET_SELECTION.md`,
`METRIC_DEFINITIONS.md`, `EXPERIMENT_PROTOCOL.md`, `FAIRNESS_AND_LIMITATIONS.md`,
`CAPABILITY_MATRIX.md` (this directory).

## Implementable on available CPU-only hardware
- E1 long-term retrieval: synthetic facts + small public subsets, baselines A, B, F, G; partial C/D labelled lexical approximation.
- E2 semantic paging: same tasks with fixed 4096/2048/1024 token budgets; measure tokens, faults, accuracy.
- E3 adaptive policy: deterministic vs adaptive CMMU on identical workload seeds.
- E4 verification: synthetic correct/outdated/contradictory/unsupported memories; use existing integrity dataset generator.
- E5 distributed continuity: deterministic three-agent local fabric; measure continuity, RBAC denial, sync failures.
- E6 session recovery: synthetic discovery → close → resume; compare summary memory vs CMMU.
- E7 overhead: instrument existing runtime benchmark; no GPU claims.
- E8 ablation: disable one component at a time via config (existing ablation helpers).

Commands currently available for implementation checks (not final scientific results):
`python -m app.main runtime benchmark`, `integrity benchmark`, `distributed benchmark`, `multimodal benchmark`, `benchmark`.

## Requires hosted or unavailable infrastructure
- E1/E6 with real LLM answer correctness across providers (needs API credentials and cost tracking).
- Baseline E: Mem0 / Letta installation and credential setup.
- Native KV-cache comparisons: vLLM/LMCache + GPU host.
- Dense vector RAG: sentence-transformers model download or remote embedding API.
- Full public datasets with long-context generation and licensed redistribution.
- Network-partition and multi-node synchronization experiments.

## Status
Design only. No new benchmark has been executed for this prompt, and no performance claim is made.
