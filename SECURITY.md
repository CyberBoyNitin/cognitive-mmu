# Security

Core controls: namespace isolation, default-private memory, RBAC
(read/write/share), tenant checks, revocation propagation, upload MIME/size
validation, SSRF-deny-by-default for remote URLs, sanitized telemetry, audit
events, checksums, and schema migrations with `CREATE TABLE IF NOT EXISTS`.

The API is local by default. Add authentication before exposing beyond
localhost. No credentials are hard-coded; all providers read environment
variables. Verification metadata cannot be changed by unauthorized agents;
attempts are logged. Quarantined/rejected memories are excluded from normal
retrieval.
