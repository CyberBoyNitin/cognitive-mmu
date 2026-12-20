# Cognitive MMU — All Benchmarks and Measured Results

Generated: 2026-12-20 10:43:28 · Source: `data/all_benchmark_results.json` and `research/external_validation/`.

This is a consolidated index. Values come from recorded JSON results. Mock/simulated components are labelled in the source suites; no new measurement is performed here.

## 1. How to run every suite

| Suite | Command |
|---|---|
| Semantic + predictive paging | `python -m app.main benchmark` |
| KV cache | `python -m app.main kv benchmark` |
| Governed memory | `python -m app.main memory benchmark` |
| Multimodal | `python -m app.main multimodal benchmark` |
| Adaptive | `python -m app.main cognitive benchmark-run` |
| Distributed | `python -m app.main distributed benchmark` |
| Integrity | `python -m app.main integrity benchmark` |
| v1.0 runtime | `python -m app.main runtime benchmark` |
| External validation | `python research/external_validation/scripts/run_all.py` |

One-command aggregation of all eight historical suites:
`python scripts/gather_benchmarks.py --out data/all_benchmark_results.json`

## 2. Suite inventory

| Suite | Scenarios / ablations | Kinds |
|---|---:|---|
| adaptive | 5 | scenario |
| distributed | 7 | ablation, scenario |
| governed_memory | 10 | scenario |
| integrity | 7 | ablation, scenario |
| kv_cache | 7 | scenario |
| multimodal | 3 | scenario |
| runtime_v1 | 3 | scenario |
| semantic_and_predictive | 8 | benchmark, predictive_benchmark |

## 3. All historical scenarios and measured values

### adaptive

| Scenario | Type | Key measured values |
|---|---|---|
| A_retrieval_efficiency | scenario | precision_at_3=0.3333; recall_at_3=1; mrr=1; ndcg=1; avg_latency_ms=56.14 |
| B_predictive_paging | scenario | avg_latency_ms=3; success=3; avg_latency_ms=3; bytes_tracked=0 |
| cache_policy_comparison | scenario | seed=11; trials=3; mean_evictions=8; mean_evictions=8; mean_evictions=8; mean_evictions=8 |
| D_long_horizon | scenario | completion_rate=0.75 |
| E_resource_efficiency | scenario | allocated_bytes=10,000,000.0; cpu_budget_bytes=1,073,741,824.0; storage_budget_bytes=10,737,418,240.0 |

### distributed

| Scenario | Type | Key measured values |
|---|---|---|
| local_only | scenario | results=0; retrieval_ms=29.211; coordination_ms=112.028; agents=3; namespaces=4; memories=2 |
| shared_no_coordination | scenario | results=1; retrieval_ms=28.423; coordination_ms=147.915; agents=3; namespaces=4; memories=2 |
| coordinated | scenario | results=1; retrieval_ms=32.094; coordination_ms=156.76; agents=3; namespaces=4; memories=3 |
| ablation:governance | ablation | events=2 |
| ablation:synchronization | ablation | events=3 |
| ablation:conflict_resolution | ablation | events=3 |
| ablation:scheduler | ablation | events=3 |

### governed_memory

| Scenario | Type | Key measured values |
|---|---|---|
| A_longmem | scenario | answer_hits=0; answer_recall=0 |
| B_locomo | scenario | dialogues=5; retrieval_results=0 |
| C_memoryagentbench | scenario | answer_hits=0; answer_recall=0 |
| D_consolidation_quality | scenario | candidates=2; approved=1; semantic_facts=0; procedures=0; false_procedure_creation=0 |
| E_contradiction | scenario | incorrect_overwrite_rate=0 |
| F_poisoning | scenario | poisoned_memory_acceptance_rate=1 |
| G_selective_forgetting | scenario | utility=0 |
| H_procedural_learning | scenario | — |
| I_consolidation_cost | scenario | latency_ms=144.081; latency_ms=524.176; latency_ms=512.57; latency_ms=947.576; latency_ms=350.4 |
| J_llm_consolidation | scenario | prompt_tokens=58; completion_tokens=0 |

### integrity

| Scenario | Type | Key measured values |
|---|---|---|
| standard_semantic | scenario | retrieval_precision=0.5; false_acceptance_rate=1; false_rejection_rate=0; latency_ms=0.013; verification_success_rate=0 |
| governed_provenance | scenario | retrieval_precision=0.5; false_acceptance_rate=1; false_rejection_rate=0; latency_ms=3.301; verification_success_rate=0 |
| trust_aware | scenario | retrieval_precision=1; false_acceptance_rate=0; false_rejection_rate=0; latency_ms=1,215.0; verification_success_rate=0.5 |
| ablation:verification | ablation | UNVERIFIED=5; CONFLICTED=1; events=1 |
| ablation:temporal | ablation | VERIFIED=1; UNVERIFIED=4; CONFLICTED=1; events=3 |
| ablation:drift | ablation | VERIFIED=1; UNVERIFIED=5; events=2 |
| ablation:quarantine | ablation | VERIFIED=1; UNVERIFIED=4; CONFLICTED=1; events=3 |

### kv_cache

| Scenario | Type | Key measured values |
|---|---|---|
| exact_prefix | scenario | cache_hits=2; prefill_tokens_total=18; prefill_tokens_avoided=36; prefill_latency_ms_total=0.12 |
| baseline_comparison | scenario | cache_hits=2; prefill_tokens_total=18; prefill_tokens_avoided=36; prefill_latency_ms_total=0.103; prefill_tokens_total=54; latency_ms_total=0.099 |
| hierarchy | scenario | byte_count=544; byte_count=544; byte_count=544; byte_count=544; capacity_bytes=67,108,864.0; used_bytes=544 |
| semantic_materialization | scenario | — |
| long_horizon | scenario | cache_hits=0; prefill_tokens_total=175; prefill_tokens_avoided=0 |
| integrity | scenario | valid=0; invalid_removed=0 |
| memory_pressure | scenario | cpu_used_bytes=288; cpu_capacity_bytes=512 |

### multimodal

| Scenario | Type | Key measured values |
|---|---|---|
| vertical_slice | scenario | context_tokens=404 |
| D_cross_modal_retrieval | scenario | temporal_window_hits=2 |
| F_modality_ablation | scenario | text_only_results=0; full_results=10 |

### runtime_v1

| Scenario | Type | Key measured values |
|---|---|---|
| basic | scenario | retrieval_accuracy=1; latency_ms=54.128; context_tokens=0 |
| deterministic | scenario | retrieval_accuracy=1; latency_ms=56.164; context_tokens=0 |
| adaptive | scenario | retrieval_accuracy=1; latency_ms=52.627; context_tokens=0 |

### semantic_and_predictive

| Scenario | Type | Key measured values |
|---|---|---|
| A_multi_hop_memory_retrieval | benchmark | document_count=16; answer_accuracy=1; retrieval_precision_at_5=0.5; retrieval_recall=1; total_source_corpus_tokens=6,451.0; max_l1_tokens=2,298.0 |
| B_context_budget_stress | benchmark | corpus_tokens=12,187.0; initial_l1_tokens=762; final_l1_tokens=1,269.0; total=2; successful=2; failed=0 |
| C_long_horizon_constraint_retention | benchmark | end_to_end_latency_ms=5,386.0 |
| A_predictive_page_retrieval | predictive_benchmark | answer_accuracy=1; predicted_relevant_recall=0; useful_prefetch_precision=0; fault_success_rate=1; retrieval_latency_ms=71.6717; prefetch_latency_ms=0.0025 |
| B_long_horizon_codebase_investigation | predictive_benchmark | answer_accuracy=0; task_latency_ms=3,573.7; answer_accuracy=1; task_latency_ms=2,024.8; answer_accuracy=1; task_latency_ms=1,375.7 |
| C_memory_thrashing | predictive_benchmark | — |
| D_retrieval_quality | predictive_benchmark | nodes=8; edges=12; PRECEDES=4; SAME_DOCUMENT=4; SAME_ENTITY=4; document_structure=8 |
| E_context_and_performance | predictive_benchmark | answer_accuracy=1; count=2; count=2; count=2; count=2; answer_accuracy=1 |

## 4. External validation experiments

Latest run: `20261220T100945_24b870` (raw observations in `research/external_validation/RAW/`).

| Experiment | Key measured means (n=5) |
|---|---|
| A | full_context: precision_at_k=0.2286, recall_at_k=0.7143, mrr=0.3333, ndcg=0.4275; conversation_summary: precision_at_k=0, recall_at_k=0, mrr=0, ndcg=0; lexical_top_k: precision_at_k=0.2571, recall_at_k=0.8571, mrr=0.8571, ndcg=0.8571; hybrid: precision_at_k=0.2571, recall_at_k=0.8571, mrr=0.8571, ndcg=0.8571; cognitive_mmu_deterministic: precision_at_k=0.2857, recall_at_k=1, mrr=0.8857, ndcg=0.9124 |
| B | budget_2048: context_tokens=40.75, retrieval_accuracy=1, latency_ms=162.1299; budget_4096: context_tokens=40.75, retrieval_accuracy=1, latency_ms=204.8101; budget_8192: context_tokens=40.75, retrieval_accuracy=1, latency_ms=176.3925 |
| C | cognitive_mmu_verification: evidence_coverage=0.8333, detection_precision=1, detection_recall=0.75 |
| D | demand: page_faults=4, cache_hits=0, prefetch_precision=0, latency_ms=410.9068; fixed: page_faults=4, cache_hits=0, prefetch_precision=1, latency_ms=889.7555; predictive: page_faults=4, cache_hits=0, prefetch_precision=0.8, latency_ms=5,989.2; adaptive: page_faults=4, cache_hits=0, prefetch_precision=0.8, latency_ms=4,039.2 |
| E | lru: hit_rate=0.274, latency_ms=3.8874; lfu: hit_rate=0.291, latency_ms=1.8056; fifo: hit_rate=0.269, latency_ms=4.3359; cmu_hybrid: hit_rate=0.288, latency_ms=2.4056; cmu_adaptive: hit_rate=0.304, latency_ms=83.36 |
| F | summary_baseline: session1_recall=1, session2_recall=1, prompt_tokens=21, completion_tokens=16; cognitive_mmu: session1_recall=1, session2_recall=1, prompt_tokens=21, completion_tokens=16 |

## 5. Design-only benchmarks

`benchmarks/design/` contains the scientific protocol for future experiments (research questions, baselines, datasets, metrics, fairness, execution plan). Those experiments are not yet executed.

## 6. Interpretation limits

- GPU, vLLM, LMCache and SGLang paths were not available; KV cache results are simulated.
- Multimodal extraction adapters are deterministic mocks; originals are preserved.
- Public dataset subsets use lexical-proxy relevance where gold answers require reasoning.
- The local tiny GPT-2 is a real model but weak; answer correctness is not claimed.
- No Mem0, Letta, hosted LLM or dense-vector RAG comparison was executed.
