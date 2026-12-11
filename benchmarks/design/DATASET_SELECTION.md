# Dataset Selection

## Public datasets (candidates)

| Dataset | Loader in repo | Task fit | License status | Decision |
|---|---|---|---|---|
| LongMemEval (`xiaowu0162/longmemeval-cleaned`, `longmemeval_s_cleaned.json`) | `app/evaluation/public_datasets.py` | long-term recall, temporal updates | Card reports `unspecified` | Candidate; requires license review before publication use. Local small subset only |
| LoCoMo (`Aman279/Locomo`, `locomo.csv`) | loader present | multi-session dialogue, single/multi-hop | `unspecified` | Candidate; files available locally, no answer labels in this mirror → use for retrieval/reconstruction only |
| MemoryAgentBench (`ai-hyz/MemoryAgentBench`, Accurate_Retrieval parquet) | loader present | accurate retrieval, conflict, long-range | `unspecified` | Candidate; use subset with explicit license review |

No full-corpus benchmarking is proposed yet: only deterministic subsets with fixed seeds will be used, and licensing/citation must be resolved before released results.

## Synthetic workloads (controlled)

Use existing deterministic generators in `app/evaluation/synthetic_dataset.py`,
`memory_benchmark.py`, `integrity_benchmark.py`, `distributed_benchmark.py` and
`multimodal_benchmark.py`. Extend with:
- stable facts, changed specifications, contradictory claims, missing evidence;
- multi-session task recovery with an original discovery then resumed work;
- three-agent collaboration with private/shared namespaces;
- resource-constrained runs with fixed context/storage budgets.

Every synthetic workload must be versioned with a seed, generator version and content hash.
