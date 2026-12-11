# Distributed Memory Exchange Protocol (v0.8)

## Message schema

`MemoryExchange` fields: `operation`, `memory_id`, `source_agent_id`,
`destination_scope`, `task_id`, `content_reference`, `semantic_descriptor`,
`provenance`, `confidence`, `version`, `timestamp`, `access_policy`.

All messages are validated before execution. Unsupported operations are rejected.

## Operations

| Operation | Effect |
|---|---|
| `PUBLISH_MEMORY` | creates a versioned memory in a namespace |
| `REQUEST_MEMORY` | returns memory only if read permission is granted |
| `SHARE_MEMORY` | grants read access; requires share permission |
| `UPDATE_MEMORY` | optimistic version check; owner or write-grant required |
| `REVOKE_ACCESS` | removes a grant; subsequent requests are denied |
| `ACKNOWLEDGE_MEMORY` | records sync completion |
| `RESOLVE_CONFLICT` | applies a documented resolution policy |

## Events

`AGENT_REGISTERED`, `MEMORY_PUBLISHED`, `MEMORY_SHARED`, `MEMORY_UPDATED`,
`MEMORY_REVOKED`, `MEMORY_SYNC_STARTED/COMPLETED/FAILED`,
`MEMORY_CONFLICT_DETECTED/RESOLVED`, `DISTRIBUTED_RETRIEVAL_STARTED/COMPLETED`.

Each event has an idempotency key; repeated delivery does not create duplicate events.
