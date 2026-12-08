# Benchmark Methodology v0.4

Run `python -m app.main memory benchmark`. The suite creates isolated
temporary LifecycleStores per scenario and measures real controller state.

| Scenario | What it measures |
|---|---|
| A LongMem | cross-session recall, temporal facts, supersession |
| B LoCoMo | multi-session conversational recall |
| C MemoryAgentBench | retrieval accuracy, test-time learning, long-range recall, selective forgetting decision |
| D Consolidation quality | candidate approvals, facts and procedures against synthetic targets |
| E Contradiction | conflict categories, overwrite rate, provenance preservation |
| F Poisoning | detected flags, trusted-fact count, unauthorized share attempts, acceptance rate |
| G Selective forgetting | deletion, dependent propagation, hidden-index results, audit payload minimization |
| H Procedural learning | validation gate, reference availability, unsafe automation blocking |
| I Consolidation cost | candidates, approvals, latency and fact counts across five policies |

Results are JSON with a markdown summary. The suite does not download public
benchmark datasets (LongMemEval/LoCoMo/MemoryAgentBench) in this environment;
the scenarios are synthetic analogues with known structure. No real LLM
consolidation is invoked — consolidation is deterministic policy evaluation.
Report task accuracy separately from memory efficiency; do not claim
human-like memory or perfect poison resistance.
