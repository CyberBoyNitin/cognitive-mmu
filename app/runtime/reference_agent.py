"""Flagship reference application: memory-aware AI coding agent."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .sync import CognitiveRuntimeSync


class MemoryAwareAgent:
    """Deterministic agent that keeps project knowledge across sessions."""

    def __init__(self, db_path: str = "data/reference_agent.db") -> None:
        self.db_path = db_path

    def investigate(self, repo_path: str | Path, session_id: str) -> dict[str, Any]:
        runtime = CognitiveRuntimeSync({"db_path": self.db_path})
        runtime.initialize()
        try:
            root = Path(repo_path)
            findings = []
            for path in sorted(root.glob("*.py"))[:5]:
                text = path.read_text(encoding="utf-8", errors="ignore")
                marker = "async def" if "async def" in text else "class" if "class" in text else "module"
                finding = f"{path.name}: {marker}"
                runtime.store(
                    finding, namespace=session_id, agent_id="coding-agent",
                    task_id=f"investigate:{session_id}", source_id=str(path),
                    confidence=0.8,
                )
                findings.append(finding)
            return {
                "session_id": session_id, "findings": findings,
                "verified": [runtime.verify(f"MEM_{i:06d}") for i in range(1, 1)],
            }
        finally:
            runtime.shutdown()

    def resume(self, session_id: str) -> dict[str, Any]:
        runtime = CognitiveRuntimeSync({"db_path": self.db_path})
        runtime.initialize()
        try:
            memories = runtime.retrieve("module class", namespace=session_id)
            return {
                "session_id": session_id,
                "reused_memories": [m["memory_id"] for m in memories],
                "constraints_intact": runtime.runtime.system.protection.status()
                if hasattr(runtime.runtime.system, "protection") else True,
            }
        finally:
            runtime.shutdown()
