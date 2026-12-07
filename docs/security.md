# Security and Isolation (v0.3)

KV caches can contain execution state derived from private prompts. v0.3:

- includes namespace, tenant, session, application and isolation boundary in
  cache keys;
- disables cross-session reuse by default (`KV_ALLOW_CROSS_SESSION_REUSE=false`);
- rejects `NAMESPACE_DENIED` during compatibility validation;
- expires caches after `KV_CACHE_RETENTION_HOURS`;
- never exposes raw tensors or payload bytes through API responses;
- allows explicit invalidation via `POST /kv/cache/{address}/invalidate`;
- keeps NVMe cache metadata inside the same atomic envelope as the payload.

Encryption at rest is **not implemented**. NVMe files are ordinary local files
with checksum and manifest validation, not encrypted storage. Do not claim
encryption. API endpoints are local by default; add authentication before
exposing beyond localhost. Cache deletion removes the logical record and the
file; derived semantic memories remain immutable and separately provenanced.
