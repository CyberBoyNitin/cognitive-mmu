# v0.8 Security Model

- **Identity**: every agent has an `agent_id`, owner, role, tenant and status.
- **Default private**: a new memory is readable only by its owner unless a grant exists.
- **RBAC**: `read`, `write`, `share` permissions are explicit and recorded with the granting agent.
- **Namespace isolation**: private namespaces are never visible via shared retrieval.
- **Tenant isolation**: cross-tenant access is denied even with a grant.
- **Revocation**: removes grants immediately; subsequent retrievals are denied.
- **Similarity is not authorization**: retrieval scores are computed only after permission checks.
- **Audit**: every registration, grant, revoke, publish, update, sync and conflict resolution is logged.
- **Integrity**: memory records carry a SHA-256 hash of content + descriptor.

No real-person identification, secret exposure or bypass of v0.4 governance is implemented.
