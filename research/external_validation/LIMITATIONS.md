# Limitations and Blocked Experiments

## Not executed here
- **Hosted LLM end-to-end:** no `MODEL_API_KEY`. Reproduce with:
  `set MODEL_API_KEY=...` and `set MODEL_NAME=...` then rerun `run_all.py` with a
  provider-configured LLM adapter.
- **Mem0 / Letta:** packages not installed; no fair comparison attempted.
- **Dense vector RAG:** `sentence_transformers` unavailable; lexical top-K is reported separately.
- **vLLM / LMCache / SGLang:** no wheels/GPU; KV results are simulation only.
- **Real multimodal understanding:** extraction adapters are deterministic mocks.
- **Full public datasets:** only small deterministic subsets used; licenses unspecified.

## Interpretation limits
Public-dataset relevance in Experiment A is lexical proxy, not gold answer
reasoning. The tiny local GPT-2 in Experiment F is a real model but weak;
answer correctness was not claimed. Prefetch reduced waste but did not reduce
explicit page faults; adaptive caching underperformed LRU/LFU in the recorded
workload. These are negative findings and are preserved.
