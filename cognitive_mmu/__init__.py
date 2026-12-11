"""Cognitive MMU v1.0 — Unified Cognitive Memory Runtime SDK.

Example:
    from cognitive_mmu import CognitiveRuntime

    runtime = CognitiveRuntime()
    await runtime.initialize()
    await runtime.memory.store("Project uses FastAPI", namespace="project-alpha")
    results = await runtime.memory.retrieve("backend", namespace="project-alpha")
    await runtime.shutdown()
"""
from app.runtime.config import RuntimeConfig
from app.runtime.exceptions import (
    NamespaceNotFound,
    RuntimeClosed,
    RuntimeConfigurationError,
    RuntimeNotInitialized,
)
from app.runtime.models import UnifiedMemoryRecord
from app.runtime.runtime import CognitiveRuntime
from app.runtime.sync import CognitiveRuntimeSync

__version__ = "1.0.0"
__all__ = [
    "CognitiveRuntime", "CognitiveRuntimeSync", "RuntimeConfig",
    "UnifiedMemoryRecord", "RuntimeConfigurationError", "RuntimeNotInitialized",
    "RuntimeClosed", "NamespaceNotFound", "__version__",
]
