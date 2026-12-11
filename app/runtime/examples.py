"""Executable integration examples for the v1.0 SDK (no external APIs)."""
from __future__ import annotations

from typing import Any

from .sync import CognitiveRuntimeSync


def basic_chatbot() -> dict[str, Any]:
    with_runtime = CognitiveRuntimeSync({"db_path": "data/examples_chatbot.db"})
    with_runtime.initialize()
    try:
        with_runtime.store("The project uses FastAPI and SQLite", namespace="chat")
        results = with_runtime.retrieve("backend stack", namespace="chat")
        return {"example": "basic_chatbot", "results": len(results)}
    finally:
        with_runtime.shutdown()


def persistent_assistant(session_id: str = "session-1") -> dict[str, Any]:
    runtime = CognitiveRuntimeSync({"db_path": "data/examples_assistant.db"})
    runtime.initialize()
    try:
        runtime.store("User prefers Python", namespace=session_id, memory_type="PREFERENCE")
        recalled = runtime.retrieve("language preference", namespace=session_id)
        return {"example": "persistent_assistant", "session": session_id,
                "recalled": len(recalled)}
    finally:
        runtime.shutdown()


def coding_agent() -> dict[str, Any]:
    from .reference_agent import MemoryAwareAgent

    agent = MemoryAwareAgent(db_path="data/examples_coding_agent.db")
    first = agent.investigate(".", session_id="coding-session")
    second = agent.resume("coding-session")
    return {"example": "coding_agent", "discoveries": first["findings"],
            "reused": second["reused_memories"]}


def multi_agent_research() -> dict[str, Any]:
    runtime = CognitiveRuntimeSync({"db_path": "data/examples_multiagent.db", "multi_agent": True})
    runtime.initialize()
    try:
        runtime.runtime.system.fabric.register_agent("researcher", role="research")
        runtime.runtime.system.fabric.register_agent("reviewer", role="review")
        runtime.store("JWT expiry required", namespace="team", agent_id="researcher")
        results = runtime.retrieve("JWT")
        return {"example": "multi_agent_research", "results": len(results)}
    finally:
        runtime.shutdown()


def document_intelligence() -> dict[str, Any]:
    runtime = CognitiveRuntimeSync({"db_path": "data/examples_documents.db"})
    runtime.initialize()
    try:
        mm = runtime.runtime.multimodal
        mm.assets.register_asset(
            b"Project specification uses PostgreSQL", "spec.txt", "document"
        )
        results = runtime.retrieve("PostgreSQL")
        return {"example": "document_intelligence", "results": len(results)}
    finally:
        runtime.shutdown()


EXAMPLES = {
    "chatbot": basic_chatbot,
    "assistant": persistent_assistant,
    "coding_agent": coding_agent,
    "multi_agent": multi_agent_research,
    "documents": document_intelligence,
}
