# Statistical Analysis

All tables in `REPORTS/COGNITIVE_MMU_EXTERNAL_VALIDATION.md` are generated from
`RESULTS/*<run_id>.json`, which are aggregates of `RAW/*<run_id>.jsonl`.

For each metric and condition we report n, mean, median, standard deviation,
95% CI half-width (`1.96 * sd / sqrt(n)`), min and max. Cohen's d is computed
for CMMU-deterministic versus lexical retrieval latency.

Sample size: 5 measured trials per condition (warm-up seed 0 excluded).
This is sufficient for descriptive initial evidence, not for strong significance
claims. Important latency comparisons should be repeated with 20+ trials and a
hosted or fixed local provider before publication.

No unfavorable trial was removed. Failures are recorded in the run manifest
under `RUNS/<run_id>.json`.
