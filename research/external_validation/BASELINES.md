# Baselines

| ID | Baseline | Implementation | Fairness controls | Status in this environment |
|---|---|---|---|---|
| A | Full context | All facts in one prompt when budget allows | Same facts/budget | Implementable for small datasets; N/A large |
| B | Conversation summary | Deterministic extractive summary + latest turns | Same facts/budget | Implementable |
| C | Vector RAG | Top-K by embedding similarity | Cannot run without dense encoder | **Not run**; lexical top-K used and labelled |
| D | Hybrid retrieval | Lexical + graph/RRF | Same facts/budget | Implementable (dense component absent) |
| E | Mem0 / Letta | External systems | Would need install + credentials | **Not run** (packages absent) |
| F | CMMU deterministic | Prefetch disabled, fixed policies | Same facts/budget | Implementable |
| G | CMMU adaptive | Feedback/policy adaptation enabled | Same facts/budget | Implementable |
| H | CMMU predictive | Semantic prefetch enabled | Same facts/budget | Implementable |
| KV | vLLM/LMCache/SGLang | Native KV reuse | Requires GPU/runtime | **Not run**; simulation only |

All answer-generation comparisons use the same local model, temperature, max
tokens and prompt template. Retrieval-only experiments use no LLM generation.
