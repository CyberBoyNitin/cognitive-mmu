# v0.9 Distributed Verification

Verification results carry `verified_by`. When memories are shared through the
v0.8 fabric, provenance, evidence references, verification history and
timestamps remain attached. An agent must not automatically trust another
agent's claim: `verified_by != "system"` marks the result for independent
revalidation under stricter trust policies. Unauthorized agents cannot change
verification metadata; denied attempts emit `TRUST_POLICY_APPLIED` events.

Stale verification is detected from `last_verified_timestamp` versus the
configured revalidation interval. Quarantine is namespace-protected.
