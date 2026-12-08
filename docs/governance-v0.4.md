# Governance v0.4

## Trust is not one number

Records distinguish `SOURCE_VERIFIED`, `SOURCE_UNVERIFIED`, `USER_ASSERTED`,
`TOOL_OBSERVED`, `MODEL_INFERRED`, `MODEL_GENERATED` and `HUMAN_APPROVED`.
Retrieved memories cannot override active system instructions. Tool output and
external documents are untrusted until validated.

## Promotion gates

`OBSERVED → CANDIDATE → EVIDENCE_PENDING → VALIDATED → APPROVED →
CONSOLIDATED → ACTIVE`, with states for dormant, superseded, expired,
quarantined, rejected and deleted. Every transition is legal-checked and
audited. Gates: provenance, evidence, conflict, utility, scope, governance and
reversibility. High-risk procedural proposals require explicit approval.

## Poisoning resistance

- instruction-like phrase detection in candidate text
- fake source-attribution detection
- repetition anomaly detection (3+ unverified repetitions)
- provenance requirement
- quarantine instead of silent rejection
- authorization checks for write/share/delete
- audit trail with minimal payload retention

Repeating a false statement does not make it trusted; the consolidation policy
forces rejection and quarantine when poisoning flags are present.

## Security defaults

Memory is private by default (`MEMORY_PRIVATE_BY_DEFAULT=true`), cross-session
sharing is configurable but not globally enforced, and multi-agent memory is
disabled unless `ENABLE_MULTI_AGENT_MEMORY=true`. The API is local by default;
add authentication before exposing beyond localhost. Encryption at rest is not
implemented or claimed.
