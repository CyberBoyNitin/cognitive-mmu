# Baseline Matrix

| ID | Baseline | Description | Implementable here? | Notes |
|---|---|---|---|---|
| A | Full-context | Put entire corpus in context when it fits | Yes (small datasets only) | Must report token count; invalid for large corpora |
| B | Conversation-summary memory | Rolling summary + latest turns | Yes | Deterministic summarizer; no LLM required |
| C | Vector RAG | Embeddings + top-K retrieval | Partial | `sentence_transformers` absent; use configured dense adapter if installed, otherwise mark as lexical approximation and do **not** call it vector RAG |
| D | Hybrid retrieval | BM25 + dense RRF | Partial | Dense component unavailable locally; lexical-only variant must be labelled |
| E | Mem0 / Letta | External open-source memory systems | No | Not installed; cannot be fairly compared without setup. Document as untested |
| F | CMMU deterministic | CMMU with prefetch disabled, fixed policies | Yes | Primary internal control |
| G | CMMU adaptive | CMMU with feedback/policy adaptation | Yes | Compare to F, not to unrelated systems |
| KV | Inference-engine cache | vLLM prefix caching / LMCache | No | No wheels/GPU; evaluate only mock manifest/lifecycle mechanics separately |

Rules: no comparison between incompatible model providers; no comparison where one system sees more tokens; no result reported for E/KV. Record versions and configs for every run. Baseline C/D must be implemented with the same corpus, chunking and token budget before numbers are trusted.
