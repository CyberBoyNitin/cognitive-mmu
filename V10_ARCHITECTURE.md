# v1.0 Architecture — Unified Cognitive Memory Runtime

```text
                      cognitive_mmu.CognitiveRuntime
                                 |
   +-----------+ +------------+ +------------+ +--------------+ +--------------+
   | Interface | | Semantic   | | Retrieval  | | Execution    | | Governance   |
   | Layer     | | Memory     | | & Paging   | | Cache        | | & Integrity  |
   +-----------+ +------------+ +------------+ +--------------+ +--------------+
   +-----------+ +------------+ +------------+ +--------------+ +--------------+
   | Adaptive  | | Distributed| | Multimodal | | Scheduler    | | Telemetry    |
   | Optimizer | | Coordinator| | Interface  | | & Budgets    | | & Inspector  |
   +-----------+ +------------+ +------------+ +--------------+ +--------------+
                                 |
                     UnifiedMemoryStore (SQLite + file refs)
                                 |
        v0.1-v0.9 subsystems (reused, not rewritten)
```

The runtime orchestrates existing subsystems through a stable SDK. Each
component has typed inputs/outputs, configuration, error handling and tests.
Dependency direction is one-way: SDK → runtime → subsystem adapters → store.
No subsystem imports the SDK.

Stable: semantic memory, retrieval, governance, verification, distributed
local fabric, adaptive deterministic policies, CPU-only operation.
Experimental: GPU/vLLM/LMCache paths, real media understanding, LLM-assisted
verification, contextual bandits. Unsupported features are reported, not emulated.
