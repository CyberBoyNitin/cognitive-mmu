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
| J LLM consolidation | real local instruction-model proposals, prompt/completion tokens and governance outcome |

A/B/C now load real upstream files from HuggingFace (`longmemeval_s_cleaned`,
`Aman279/Locomo`, `MemoryAgentBench/Accurate_Retrieval`) and record dataset
repo, URL and license in the report. Only small deterministic subsets are used.
J uses a real local instruction model (`google/flan-t5-small`) to generate
untrusted consolidation proposals with measured prompt/completion tokens;
governance gates still decide approval. All other consolidation remains
deterministic policy evaluation. Public dataset licenses and citations must be
honored by downstream users. Report task accuracy separately from memory
efficiency; do not claim human-like memory or perfect poison resistance.
