# Cognitive MMU v1.0 Architecture

See `V10_ARCHITECTURE.md` for the full subsystem map. In short, the stable
`cognitive_mmu.CognitiveRuntime` facade orchestrates twelve logical components:
interface layer, semantic memory, retrieval/paging, execution cache,
governance, adaptive optimization, distributed coordination, verification,
multimodal interface, resource scheduler, telemetry and runtime orchestrator.

The dependency direction is SDK → runtime → subsystem adapters → SQLite store.
No subsystem imports the SDK. All core operations work on CPU with SQLite;
GPU, vLLM, LMCache and real media-understanding adapters are optional and
reported through capability interfaces rather than assumed.

Stable: semantic paging, retrieval, governance, verification, local
distributed fabric, deterministic adaptive policies, CPU-only core.
Experimental: GPU/native KV paths, real vision/speech adapters, LLM-assisted
verification, contextual bandits.
