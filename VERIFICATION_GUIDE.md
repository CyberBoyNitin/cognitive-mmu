# Verification Guide

```python
await runtime.verify("MEM_000001", verified_by="agent_b")
result = await runtime.retrieve_trusted("jwt config", policy="strict")
```

Verification uses exact-source, structured, semantic and rule-based strategies
(optional advisory LLM). States: VERIFIED, PARTIALLY_VERIFIED, UNVERIFIED,
OUTDATED, CONFLICTED, QUARANTINED, REJECTED. Every transition is audited.
`runtime.inspect(memory_id)` shows evidence, runs, transitions, temporal
validity and a plain-language explanation. Hashes prove artifact integrity,
not factual truth.
