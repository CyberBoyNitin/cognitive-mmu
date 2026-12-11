# Research Questions

Each question is falsifiable. A "no difference" or "worse" result is a valid outcome.

| RQ | Question | Experiment | Primary metrics | Falsification criterion |
|---|---|---|---|---|
| RQ1 | Does CMMU improve long-term information retrieval vs baselines at equal context budget? | E1 | Recall@K, MRR, nDCG, answer EM | No significant recall/MRR gain over hybrid RAG across seeds |
| RQ2 | Does semantic paging reduce unnecessary context consumption? | E2 | input tokens, context utilization, page fault rate, accuracy | No token reduction at equal or better accuracy |
| RQ3 | Does adaptive memory management improve resource efficiency? | E3 | latency, cache hit rate, prefetch usefulness, storage bytes | Adaptive not better than deterministic on efficiency metrics |
| RQ4 | Does verification reduce use of outdated/unsupported information? | E4 | stale-memory usage rate, false acceptance, evidence coverage | No reduction in stale/unsupported usage |
| RQ5 | Does distributed coordination improve multi-agent continuity? | E5 | cross-agent recall, unauthorized acceptance, sync failures | No continuity gain or higher failure rate |
| RQ6 | Does CMMU improve task recovery across sessions? | E6 | recovery success, repeated-discovery tokens, episode reuse | No gain over summary memory |
| RQ7 | What overhead does the architecture introduce? | E7 | ingestion ms, retrieval ms, verification ms, storage bytes | Quantify; no assumption of low overhead |
| RQ8 | Under which workloads is CMMU worse than simpler systems? | E8 | all metrics stratified by workload | Identify at least one workload where simple baselines win |

All experiments use identical datasets, budgets, seeds, model identity and generation settings.
