# v1.0 Capability Matrix

| Capability | Status | Public interface in v1.0 |
|---|---|---|
| Semantic pages / page table / virtual addresses | Stable | `runtime.memory.store/retrieve` + v0.1 API |
| Predictive paging / prefetch | Stable (heuristic) | `runtime.memory.predict`, `runtime.status()` |
| Page graph / hybrid retrieval | Stable | `runtime.memory.retrieve` |
| KV manifest / lifecycle / tiers | Stable | `runtime.execution` + `/kv/*` |
| GPU / vLLM / LMCache hardware paths | Unsupported on this host | capability reports only |
| Governed long-term memory | Stable | `runtime.governance` + `/memory/*` |
| Multimodal registry / evidence | Stable (mock extraction) | `runtime.multimodal` + `/multimodal/*` |
| Adaptive optimization | Stable (deterministic/bounded) | `runtime.adaptive` + `/adaptive/*` |
| Contextual bandit policy selection | Experimental / not implemented | — |
| Distributed fabric | Stable locally | `runtime.distributed` + `/distributed/*` |
| Real network transport / CRDTs | Unsupported | — |
| Evidence verification / trust states | Stable | `runtime.verification` + `/integrity/*` |
| LLM-assisted verification | Experimental, advisory | disabled by default |
| SDK / runtime orchestration | Stable in v1.0 | `cognitive_mmu.CognitiveRuntime` |
| Reference agent / examples | Stable in v1.0 | `cognitive_mmu.examples`, `reference_agent` |
| CI | Added in v1.0 | `.github/workflows/ci.yml` |

Experimental features are never exposed as stable guarantees.
