# Datasets

Public candidates integrated through `app/evaluation/public_datasets.py`:

| Dataset | Official source | License | Preparation | Split policy |
|---|---|---|---|---|
| LongMemEval-S | `xiaowu0162/longmemeval-cleaned` (`longmemeval_s_cleaned.json`) | Card reports `unspecified` — internal research use only | Cached JSON, streaming loader, first N examples by deterministic hash | `sha256(question_id + seed) % 10`: 0–6 train, 7–8 dev, 9 test |
| LoCoMo | `Aman279/Locomo` (`locomo.csv`) | `unspecified` | CSV turns parsed; no answer labels in this mirror → retrieval/reconstruction only | Hash of `dialogue_id`, same 70/20/10 policy |
| MemoryAgentBench | `ai-hyz/MemoryAgentBench` (Accurate_Retrieval parquet) | `unspecified` | Parquet subset; question/answer/context | Hash of question text |

No transformations modify questions or gold answers. Test-split identifiers are
excluded from development. If a remote file is unavailable, the adapter reports
the blocker and uses a clearly labelled synthetic fallback; no fallback result
is presented as an external-dataset result.

Synthetic datasets: deterministic fact/update/contradiction/noise generators with
version and seed recorded per run.
