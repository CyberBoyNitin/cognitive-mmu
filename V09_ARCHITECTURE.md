# v0.9 Architecture — Memory Integrity & Self-Verification

```text
Stored Memory + Evidence Records
        |
 EvidenceVerifier (exact_source, structured, semantic, rule_based, optional LLM)
        |  VerificationResult (score, status, reasons, coverage, latency)
        v
 TrustClassifier (state machine + recorded transitions)
        |
 TemporalValidity + DriftDetector --> OUTDATED / CONFLICTED
        |
 RevalidationScheduler (priority, due dates, bounded batch)
        |
 TrustAwareRetrieval (strict | balanced | exploratory)
        |
 QuarantineManager + IntegrityInspector + VerificationTelemetry
```

v0.9 does not replace v0.1–v0.8 subsystems. It adds an active verification
layer that evaluates stored memories *before reuse*. Semantic similarity never
overrides verification status. A hash proves artifact integrity, not truth.
