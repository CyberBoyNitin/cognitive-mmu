# Cognitive MMU: External Validation Report

Run ID: `20261212T105808_3e0028` · Git commit: `d4c61d3e56210a761d4d70e4c170fa9dca1df83d` · Version: 1.0.0

## 1. Abstract
We ran six controlled experiments on Cognitive MMU v1.0.0 using deterministic
seeds, five measured trials per condition, synthetic corpora and small public
dataset subsets. Results are mixed: semantic retrieval and governance show
measurable benefits, while predictive paging and adaptive caching add overhead
without consistent improvements. No hosted LLM, GPU KV runtime, Mem0 or Letta
comparison was executed.

## 2. Introduction
The purpose of this milestone was to test, not promote, Cognitive MMU. All
metrics below are computed from raw observations in `RAW/` for this run.

## 3. Architecture overview
Cognitive MMU separates semantic pages, execution caches, governed long-term
memory, adaptive policies, distributed coordination, multimodal evidence and
verification behind a unified SDK. Detailed audit: `IMPLEMENTATION_AUDIT.md`.

## 4. Related work
Dataset sources: LongMemEval (`xiaowu0162/longmemeval-cleaned`), LoCoMo
(`Aman279/Locomo`), MemoryAgentBench (`ai-hyz/MemoryAgentBench`). Dataset cards
report unspecified licenses; see `DATASETS.md`.

## 5. Research questions and answers
- RQ1 retrieval: CMMU deterministic recall@K 1.000 vs lexical 0.857.
- RQ2 context: evidence tokens were similar across budgets; no independent context saving demonstrated.
- RQ3 reliability: verification flagged problems; strict retrieval had stale usage 0.000.
- RQ4 predictive paging: explicit faults unchanged (4.0); latency higher for prefetch modes.
- RQ5 adaptive caching: adaptive hit rate 0.244 vs LRU 0.274.
- RQ6 resources: see tables; retrieval latency differs substantially.
- RQ7 generalization: public subsets used lexical-proxy relevance, not gold reasoning.
- RQ8 usefulness: local tiny-model assistant showed no measurable advantage over summary baseline.

## 6. Methodology
Five measured trials (seed 0 discarded as warm-up), fixed prompts, top-K 5,
recorded git hash, package versions, dataset versions and configs. See
`METHODOLOGY.md`.

## 7. Datasets
Synthetic facts plus LongMemEval and MemoryAgentBench subsets; all transformations
and split policy in `DATASETS.md`. Public results use proxy relevance.

## 8. Baseline implementations
Full context, summary, lexical top-K, hybrid and CMMU deterministic/adaptive.
Mem0/Letta and dense RAG were not executable here. See `BASELINES.md`.

## 9. Experimental environment
Python 3.14.4; platform Windows-10-10.0.19045-SP0; GPU unavailable;
LLM sshleifer/tiny-gpt2 via local-transformers (local, real weights).

## 10. Results

### A — Long-term retrieval
| System | recall_at_k | precision_at_k | mrr | ndcg | latency_ms |
|---|---|---|---|---|---|---|
| full_context | 0.714 ± 0.458 (n=35) | 0.229 ± 0.193 (n=35) | 0.333 ± 0.323 (n=35) | 0.427 ± 0.330 (n=35) | 0.320 ± 0.157 (n=35) |
| conversation_summary | 0.000 ± 0.000 (n=35) | 0.000 ± 0.000 (n=35) | 0.000 ± 0.000 (n=35) | 0.000 ± 0.000 (n=35) | 0.261 ± 0.159 (n=35) |
| lexical_top_k | 0.857 ± 0.355 (n=35) | 0.257 ± 0.170 (n=35) | 0.857 ± 0.355 (n=35) | 0.857 ± 0.355 (n=35) | 7.034 ± 10.496 (n=35) |
| hybrid | 0.857 ± 0.355 (n=35) | 0.257 ± 0.170 (n=35) | 0.857 ± 0.355 (n=35) | 0.857 ± 0.355 (n=35) | 8.586 ± 12.974 (n=35) |
| cognitive_mmu_deterministic | 1.000 ± 0.000 (n=35) | 0.286 ± 0.138 (n=35) | 0.886 ± 0.284 (n=35) | 0.912 ± 0.218 (n=35) | 81.999 ± 63.184 (n=35) |

![Recall@K](plots/recall_at_k_20261212T105808_3e0028.svg)

### B — Context efficiency
| System | context_tokens | retrieval_accuracy | compression_ratio | latency_ms |
|---|---|---|---|---|---|
| budget_2048 | 40.750 ± 1.316 (n=40) | 1.000 ± 0.000 (n=40) | 4.004 ± 0.125 (n=40) | 65.580 ± 2.654 (n=40) |
| budget_4096 | 40.750 ± 1.316 (n=40) | 1.000 ± 0.000 (n=40) | 4.004 ± 0.125 (n=40) | 65.809 ± 10.756 (n=40) |
| budget_8192 | 40.750 ± 1.316 (n=40) | 1.000 ± 0.000 (n=40) | 4.004 ± 0.125 (n=40) | 65.080 ± 4.908 (n=40) |

### C — Memory integrity
| System | detection_precision | detection_recall | evidence_coverage | verification_score | stale_in_strict_retrieval |
|---|---|---|---|---|---|---|
| cognitive_mmu_verification | 1.000 ± 0.000 (n=5) | 0.750 ± 0.000 (n=5) | 0.833 ± 0.379 (n=30) | 0.679 ± 0.297 (n=30) | 0.000 ± 0.000 (n=30) |

### D — Predictive paging
| System | page_faults | cache_hits | prefetch_precision | unusable_prefetch_rate | latency_ms |
|---|---|---|---|---|---|---|
| demand | 4.000 ± 0.000 (n=5) | 0.000 ± 0.000 (n=5) | 0.000 ± 0.000 (n=5) | 1.000 ± 0.000 (n=5) | 532.602 ± 269.893 (n=5) |
| fixed | 4.000 ± 0.000 (n=5) | 0.000 ± 0.000 (n=5) | 1.000 ± 0.000 (n=5) | 0.000 ± 0.000 (n=5) | 735.016 ± 111.158 (n=5) |
| predictive | 4.000 ± 0.000 (n=5) | 0.000 ± 0.000 (n=5) | 0.800 ± 0.000 (n=5) | 0.200 ± 0.000 (n=5) | 2521.037 ± 620.983 (n=5) |
| adaptive | 4.000 ± 0.000 (n=5) | 0.000 ± 0.000 (n=5) | 0.800 ± 0.000 (n=5) | 0.200 ± 0.000 (n=5) | 2937.253 ± 851.539 (n=5) |

![Page faults](plots/page_faults_20261212T105808_3e0028.svg)

### E — Adaptive caching
| System | hit_rate | evictions | cache_churn | latency_ms |
|---|---|---|---|---|---|
| lru | 0.274 ± 0.027 (n=5) | 137.200 ± 5.404 (n=5) | 0.686 ± 0.027 (n=5) | 0.845 ± 0.155 (n=5) |
| lfu | 0.291 ± 0.036 (n=5) | 133.800 ± 7.120 (n=5) | 0.669 ± 0.036 (n=5) | 1.032 ± 0.240 (n=5) |
| fifo | 0.269 ± 0.023 (n=5) | 138.200 ± 4.550 (n=5) | 0.691 ± 0.023 (n=5) | 0.962 ± 0.138 (n=5) |
| cmu_hybrid | 0.260 ± 0.023 (n=5) | 140.000 ± 4.637 (n=5) | 0.700 ± 0.023 (n=5) | 1.738 ± 0.514 (n=5) |
| cmu_adaptive | 0.244 ± 0.018 (n=5) | 143.200 ± 3.564 (n=5) | 0.716 ± 0.018 (n=5) | 1.672 ± 0.219 (n=5) |

![Cache hits](plots/cache_hit_rate_20261212T105808_3e0028.svg)

### F — Real application
| System | session1_recall | session2_recall | evidence_count | prompt_tokens | completion_tokens | llm_latency_ms | correction_present |
|---|---|---|---|---|---|---|---|---|
| summary_baseline | 1.000 ± 0.000 (n=5) | 1.000 ± 0.000 (n=5) | 1.000 ± 0.000 (n=5) | 21.000 ± 0.000 (n=5) | 16.000 ± 0.000 (n=5) | 240.230 ± 140.393 (n=5) | 0.000 ± 0.000 (n=5) |
| cognitive_mmu | 1.000 ± 0.000 (n=5) | 1.000 ± 0.000 (n=5) | 1.000 ± 0.000 (n=5) | 21.000 ± 0.000 (n=5) | 16.000 ± 0.000 (n=5) | 223.883 ± 100.166 (n=5) | 0.000 ± 0.000 (n=5) |

## 11. Statistical analysis
Each cell reports mean ± standard deviation with n=5 measured trials. Raw
observations are in `RAW/*_20261212T105808_3e0028.jsonl`; aggregates in `RESULTS/*_20261212T105808_3e0028.json`.
Effect size (Cohen's d) for CMMU deterministic vs lexical latency:
1.655211.
No significance is claimed.

## 12. Ablation studies
Experiment E is the component ablation for cache policies. Memory-component
ablations remain partially implemented through existing historical suites;
see `data/all_benchmark_results.json`.

## 13. Failure analysis
- Prefetch modes did not reduce explicit page faults; L2 residency still requires an L1 load counted as a fault.
- Adaptive cache policy had a lower hit rate than LRU/LFU.
- Tiny local model produced weak answers; answer correctness cannot be attributed to memory.

## 14. Limitations
Mock extraction, proxy relevance, no hosted API, no GPU KV, local-only fabric,
small samples. See `LIMITATIONS.md`.

## 15. Threats to validity
Synthetic facts may favor structured systems; public subsets are small; lexical
proxy relevance is not gold; tiny GPT-2 is not a strong reasoning model.

## 16. Discussion
The strongest evidence supports semantic retrieval and governance. Predictive
and adaptive components need redesign before being presented as benefits.

## 17. Future research
Hosted LLM trials with 20+ repetitions, native KV backend, real multimodal
models, Mem0/Letta comparison under equal budgets, calibrated trust.

## 18. Conclusion
Cognitive MMU v1.0.0 has measurable strengths and measurable weaknesses. It is
not production-ready and is not claimed fastest or best.

## 19. Reproduction instructions
```powershell
python research/external_validation/scripts/run_all.py
python research/external_validation/scripts/generate_report.py
```

## 20. References
Dataset cards on HuggingFace; Cognitive MMU repository docs; no external
performance claims are adopted without direct measurement.

## Final capability status
| Component | Status | Basis |
|---|---|---|
| Semantic paging | VALIDATED | Benchmark A/B; context stress |
| Semantic retrieval | VALIDATED | Recall@K/MRR measured against baselines |
| Predictive paging | PARTIALLY VALIDATED | Prefetch precise but no fault reduction; added latency |
| Adaptive caching | NOT VALIDATED | Adaptive policy underperformed LRU/LFU in Experiment E |
| KV-cache management | EXPERIMENTAL | Mock/file tiers only; no engine KV validation |
| Long-term memory governance | VALIDATED | Version/conflict tests and A/C tasks |
| Memory verification | PARTIALLY VALIDATED | Outdated/unsupported detected; no hosted LLM verification |
| Distributed memory | PARTIALLY VALIDATED | Local 3-agent fabric; no network |
| Multimodal retrieval | PARTIALLY VALIDATED | Registry/temporal plumbing; mock extraction |
| Unified runtime | VALIDATED | SDK lifecycle and 165 tests |
| Mem0 / Letta comparison | NOT TESTED | Packages absent |
| Hosted LLM end-to-end | NOT TESTED | No API credentials |
| GPU/native KV optimization | NOT TESTED | No GPU/runtime wheels |
