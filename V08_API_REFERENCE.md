# v0.8 API Reference

All v0.1–v0.7 endpoints remain unchanged.

## REST

| Method | Path | Purpose |
|---|---|---|
| POST | `/distributed/agents` | register an agent |
| POST | `/distributed/namespaces` | create a namespace |
| POST | `/distributed/memories` | publish a memory |
| GET | `/distributed/memories` | list memories |
| POST | `/distributed/operations` | validated memory exchange |
| POST | `/distributed/search` | authorized distributed retrieval |
| POST | `/distributed/sync/{memory_id}/{target_agent}` | synchronize a memory |
| GET | `/distributed/status` | runtime fabric state |
| GET | `/distributed/inspect/{memory_id}` | lineage, permissions, sync and conflicts |
| GET | `/distributed/conflicts` | conflict list |
| POST | `/distributed/conflicts/resolve` | apply a resolution policy |
| POST | `/distributed/permissions` | grant a permission |
| DELETE | `/distributed/permissions/{memory_id}/{agent_id}` | revoke permissions |
| GET | `/distributed/events` | idempotent event log |
| POST | `/distributed/benchmark` | run comparisons |

## Python SDK

Use `app.distributed.controller.DistributedMemoryFabric` directly:
`register_agent`, `create_namespace`, `publish`, `exchange`, `search`,
`sync.sync_memory`, `conflicts.resolve`, `inspect`, `status`.

## CLI

`python -m app.main distributed status|agents|publish|share|search|sync|conflicts|demo|benchmark`.
