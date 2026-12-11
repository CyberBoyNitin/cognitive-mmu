"""Synchronous wrapper for applications without an event loop."""
from __future__ import annotations

import asyncio
from typing import Any

from .runtime import CognitiveRuntime


class CognitiveRuntimeSync:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._runtime = CognitiveRuntime(*args, **kwargs)
        self._loop: asyncio.AbstractEventLoop | None = None

    def _run(self, coroutine: Any) -> Any:
        if self._loop is None:
            self._loop = asyncio.new_event_loop()
        return self._loop.run_until_complete(coroutine)

    def initialize(self) -> "CognitiveRuntimeSync":
        self._run(self._runtime.initialize())
        return self

    def shutdown(self) -> None:
        self._run(self._runtime.shutdown())
        if self._loop is not None:
            self._loop.close()
            self._loop = None

    def store(self, content: str, **kwargs: Any) -> dict[str, Any]:
        return self._run(self._runtime.memory.store(content, **kwargs))

    def retrieve(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        return self._run(self._runtime.memory.retrieve(query, **kwargs))

    def verify(self, memory_id: str) -> dict[str, Any]:
        return self._run(self._runtime.verify(memory_id))

    def status(self) -> dict[str, Any]:
        return self._run(self._runtime.status())

    @property
    def runtime(self) -> CognitiveRuntime:
        return self._runtime
