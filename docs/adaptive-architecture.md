# Adaptive Architecture v0.7

v0.7 adds an **Adaptive Memory Controller** over the existing v0.1–v0.6
subsystems. It does not replace them and never changes security rules,
pinned memory, system invariants or v0.3 cache compatibility checks.

## Components

- **TelemetryEngine** — persistent, sanitized event ledger with operation,
  session/task, memory id, latency, resource bytes, outcome, policy version.
- **UtilityScoringEngine** — separated, explainable access popularity,
  semantic relevance, task contribution, evidence reliability and resource
  efficiency. Scores are ranking aids, not calibrated probabilities.
- **RetrievalOptimizer** — records measured hit rate/latency per strategy and
  selects a deterministic utility winner; `hybrid` is the baseline.
- **PredictiveOptimizer** — records useful/wasted predictions and adapts the
  prediction threshold within bounded limits.
- **CachePolicyEngine** — comparable LRU, LFU, cost-aware, task-aware and
  adaptive hybrid eviction policies, with pin/in-flight protection.
- **ResourceAwareScheduler** — bounded CPU/storage/context/concurrency plans.
- **FeedbackLoop** — OBSERVE → EVALUATE → SELECT → EXECUTE → MEASURE → UPDATE.
- **DecisionInspector** — records alternatives, estimated/actual cost, expected
  benefit, outcome, confidence and a readable explanation.
- **PolicyRegistry** — versioned policy configs, activation and rollback.
- **ExperimentEngine** — reproducible policy comparison and ablation.

## Safety

Adaptation only changes memory-management policy weights and versioned configs.
Sensitive telemetry payloads are filtered. Rollback restores a previous policy
config, never deleted evidence or security rules. All values come from actual
event/state records; no hardware or model statistics are fabricated.
