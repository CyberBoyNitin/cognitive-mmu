# Methodology

- Each run has a unique run_id, git commit, package versions, config, seed, trial count and timestamps.
- 5 trials per condition for initial experiments; seed 0 is a warm-up and excluded.
- Context budgets: 2048, 4096, 8192 where supported.
- Retrieval depth K fixed per experiment (default 5).
- Local model for end-to-end checks: cached `sshleifer/tiny-gpt2` via
  `transformers.AutoModelForCausalLM`, greedy decoding, fixed max tokens; this is a
  **real local LLM**, not a hosted provider, and its answer quality is not claimed.
- Hosted provider path: existing `OpenAICompatibleModel` with `MODEL_BASE_URL`,
  `MODEL_API_KEY`, `MODEL_NAME`; not executable here without credentials.
- Retrieval-only metrics computed from ranked lists; LLM answer metrics reported separately.
- Raw observations are appended to JSONL under `RAW/`; aggregates under `RESULTS/`.
- No result is written before its experiment runs.
