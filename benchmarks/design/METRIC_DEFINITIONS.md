# Metric Definitions

Metrics are never combined into a single "quality score".

## Retrieval
- **Recall@K** = |relevant ∩ top-K| / |relevant|.
- **Precision@K** = |relevant ∩ top-K| / K.
- **MRR** = mean over queries of 1/rank of first relevant result (0 if absent).
- **nDCG@K** = DCG@K / IDCG@K with binary graded relevance, log2(rank+1).
- **Exact match** = normalized generated answer equals gold answer.
- **Answer correctness** = human/automated rubric **separate** from retrieval correctness; a verified context does not verify an answer.

## Memory quality
- **Stale-memory usage rate** = retrieved memories whose validity expired / all retrieved memories.
- **Contradiction detection precision/recall** = detected true conflicts / detected conflicts, and / all true conflicts.
- **Evidence coverage** = memories with at least one valid evidence record / all memories cited by an answer.
- **Memory update correctness** = correctly applied version/supersession operations / all update operations.

## Efficiency
- **Input tokens** = tokenizer count of the assembled prompt, including system prompt, page table and conversation.
- **Output tokens** = provider-reported completion tokens when available, else tokenizer count.
- **Context utilization** = input tokens / configured L1 budget.
- **Retrieval latency** = wall-clock from query submission to ranked result list.
- **End-to-end latency** = task start to final response.
- **Storage bytes** = SQLite DB + media files + derived artifacts.
- **CPU/RAM** = process RSS/CPU time where measurable; GPU memory only when a real backend exists.
- **API cost** = provider-reported token cost when available, otherwise `unavailable`.

## Reliability
- **Task recovery success** = resumed tasks completed / resumed tasks attempted.
- **Synchronization failures** = failed sync ops / total sync ops.
- **Cache hit rate** = hits / (hits + misses); prefetch usefulness = used prefetches / completed prefetches.
- **Page fault rate** = explicit faults / inference requests; **prefetch waste** = unused prefetches / completed prefetches.
- **Recovery after interruption** = tasks completed after simulated disconnection / interrupted tasks.

Report mean, median, standard deviation and per-trial values. Never report a number without its measurement procedure.
