"""Unified observability and decision inspector for the stable runtime."""
from __future__ import annotations

from typing import Any

from .runtime import CognitiveRuntime


class UnifiedInspector:
    def __init__(self, runtime: CognitiveRuntime) -> None:
        self.runtime = runtime

    def dashboard(self) -> dict[str, Any]:
        status = self.runtime.system
        return {
            "runtime": self.runtime.config.to_dict(),
            "pages": status.manager.get_memory_state()["l3"],
            "namespaces": len(status.store.rows("dist_namespaces", limit=10000)),
            "retrieval_events": len(status.store.rows("telemetry_events", limit=10000)),
            "verification": status.integrity.status(),
            "distributed": status.fabric.status(),
            "adaptive": status.adaptive.status(),
            "kv": status.kv.get_status(),
            "multimodal": status.multimodal.statistics(),
        }

    def explain(self, memory_id: str) -> str:
        unified = self.runtime.unified.get(memory_id) if self.runtime.unified else None
        integrity = self.runtime.system.integrity.inspector.inspect(memory_id)
        base = (
            f"{memory_id}: unified={unified.verification_status if unified else 'absent'}; "
            f"integrity={integrity.get('memory', {}).get('verification_status', 'unknown')}"
        )
        return base + "\n" + integrity.get("explanation", "")
