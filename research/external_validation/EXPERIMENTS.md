# Experiments A–F

| ID | Name | Conditions | Metrics |
|---|---|---|---|
| A | Long-term memory retrieval | full context, summary, lexical, hybrid, CMMU deterministic | Recall@K, Precision@K, MRR, nDCG, context tokens, latency |
| B | Context efficiency | 2048 / 4096 / 8192 token budgets | evidence tokens, compression ratio, accuracy, latency |
| C | Memory integrity | correct, outdated, contradictory, unsupported, wrong-source memories | detection precision/recall, evidence coverage, stale-in-strict |
| D | Predictive paging | demand, fixed, predictive, adaptive | page faults, cache hits, prefetch precision, waste, latency |
| E | Adaptive caching | LRU, LFU, FIFO, CMMU hybrid, CMMU adaptive | hit rate, evictions, churn, footprint, latency |
| F | Real application | summary baseline vs CMMU with local tiny GPT-2 | session recall, evidence count, prompt/completion tokens, latency, correction |

Experiment A uses synthetic facts plus LongMemEval and MemoryAgentBench subsets.
Public-subset relevance is a lexical proxy, never gold reasoning relevance.
Experiment F uses a real local model (not hosted) and scripted user turns; answer
quality is not claimed. Seed 0 is warm-up and discarded. Five measured trials
per condition.
