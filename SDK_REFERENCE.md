# SDK Reference

Public API (`cognitive_mmu`): `CognitiveRuntime`, `CognitiveRuntimeSync`,
`RuntimeConfig`, `UnifiedMemoryRecord`, and typed runtime errors.

Key async methods: `initialize()`, `shutdown()`, `memory.store()`,
`memory.retrieve()`, `memory.update()`, `memory.forget()`, `verify()`,
`retrieve_trusted()`, `predict()`, `quarantine()`, `status()`, `inspect()`,
`migrate()`.

Subsystem properties: `execution`, `distributed`, `adaptive`, `multimodal`,
`verification`, `governance`. These expose existing v0.3–v0.9 interfaces.

See `GETTING_STARTED.md` and `app/runtime/examples.py` for executable examples.
