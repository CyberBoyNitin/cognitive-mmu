# v0.9 Research Notes

## Demonstrated
- Evidence-based verification of stored memories with five strategies.
- Trust state machine with recorded transitions.
- Temporal validity policies, drift detection and historical preservation.
- Revalidation scheduling and trust-aware retrieval.
- Quarantine/restore and explainable inspection.
- Deterministic benchmark showing standard retrieval accepts unsupported
  claims while strict trust-aware retrieval rejects them in this dataset.

## Not demonstrated
- No claim of factual truth: verification assesses evidence consistency and integrity only.
- No calibrated probabilities; scores are explainable ranking aids.
- LLM-assisted verification is optional, advisory and untrusted.
- No real cryptographic tamper-proof ledger; transitions are append-only SQLite records with hashes where applicable.
