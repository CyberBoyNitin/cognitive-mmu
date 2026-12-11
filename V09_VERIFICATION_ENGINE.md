# v0.9 Verification Engine

Strategies (configurable via `CMMU_VERIFICATION_STRATEGIES`):

| Strategy | Check |
|---|---|
| `exact_source` | evidence source id equals memory source id and has integrity hash |
| `structured` | evidence trust level is strong and validity window open |
| `semantic` | lexical consistency between memory and evidence previews |
| `rule_based` | injection markers absent, source and confidence well-formed |
| `llm_assisted` | optional advisory callback; never trusted by itself |

Scores are averaged across available strategies. Status: `VERIFIED` ≥0.8,
`PARTIALLY_VERIFIED` ≥0.5, otherwise `UNVERIFIED`. Every strategy run and the
combined result are persisted with reasons and latency. Verification failure
is recorded, not converted into confirmation.
