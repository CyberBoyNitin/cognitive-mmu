# Getting Started

```python
import asyncio
from cognitive_mmu import CognitiveRuntime

async def main():
    runtime = CognitiveRuntime({"db_path": "data/demo.db"})
    await runtime.initialize()
    await runtime.memory.store(
        "Project uses FastAPI and SQLite",
        namespace="project-alpha",
        descriptor="backend stack",
    )
    results = await runtime.memory.retrieve("backend", namespace="project-alpha")
    print(results[0]["content_reference"])
    await runtime.shutdown()

asyncio.run(main())
```

Async context manager form:

```python
async with CognitiveRuntime() as runtime:
    await runtime.memory.store("User prefers Python", namespace="user-1")
```

CLI: `python -m app.main runtime status`.
