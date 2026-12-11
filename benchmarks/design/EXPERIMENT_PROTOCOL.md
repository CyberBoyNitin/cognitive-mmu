# Experiment Protocol

## Controlled variables (identical across all systems)
- **Model identity/version:** default deterministic MockModel; optional OpenAI-compatible provider with one fixed `MODEL_NAME`.
- **Generation:** temperature 0, fixed max output tokens, identical prompt template and system instructions.
- **Data:** fixed dataset version, seed, example count, held-out splits.
- **Budgets:** same L1 token budget, same retrieval depth K, same page size, same storage cap.
- **Hardware/software:** record OS, Python, package versions, CPU, RAM; no GPU claims.
- **Trials:** minimum 5 per condition; report all seeds.
- **Warmup:** one discarded trial per condition to exclude one-time initialization.

## Procedure
1. Register dataset and record hash/seed.
2. Initialize each system in an isolated temporary store.
3. Ingest identical content in identical order.
4. For each query/task: assemble context under the shared budget, execute retrieval, generate answer, record metrics and events.
5. For update/temporal tasks: apply the documented change, re-run retrieval, measure stale usage and conflict detection.
6. For multi-agent tasks: use the same agent roles and permissions across systems.
7. For recovery: interrupt after turn N, close session, reopen, resume, measure tokens repeated and completion.
8. Persist raw per-trial JSON before computing summaries.
9. Only then compute aggregate statistics; do not discard unfavorable trials.

## Recording
Each trial stores: experiment id, dataset version, seed, baseline id, config snapshot, package versions, per-query metrics, event counts, error log, and artifact hashes.
