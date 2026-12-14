# Final Research Assessment

1. **Supported by evidence:** semantic retrieval improves recall@K under equal budgets (Experiment A); governed memory and verification detect outdated/unsupported claims without deleting originals (Experiment C); SDK lifecycle and schema migration work (165 regression tests).
2. **Partially supported:** predictive paging produces precise prefetches but does not reduce explicit page faults and adds latency (D); distributed coordination works locally with RBAC but has no network evidence.
3. **Unsupported:** adaptive caching superiority (E), hosted LLM improvement (not tested), native KV optimization (no runtime), real multimodal understanding (mock adapters).
4. **Measurable benefits:** recall@K, MRR, provenance preservation, strict retrieval excluding stale memories.
5. **Unacceptable overhead:** predictive paging latency; CMMU retrieval latency versus lexical baseline (Cohen's d large); adaptive caching churn.
6. **Baseline comparison:** CMMU deterministic recall 1.000 vs lexical 0.857, but latency materially higher; summary baseline weakest.
7. **Important failures:** prefetch does not reduce L1 faults; adaptive policy underperforms simple policies; tiny model answer quality weak.
8. **Before public v1.0 production claims:** reduce retrieval overhead, redesign adaptive cache, add hosted LLM trials, native KV validation and 20+ trial latency studies.
9. **Differentiated contribution:** unified governance + verification + provenance across memory types is architecturally distinctive; performance superiority is not established.
10. **Next milestone:** controlled hosted-LLM validation with equal budgets, 20+ trials and native KV backend where available.

Capability statuses are listed in `REPORTS/COGNITIVE_MMU_EXTERNAL_VALIDATION.md`.
