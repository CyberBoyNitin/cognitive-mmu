"""Scope-aware distributed retrieval with provenance-preserving merge."""
from __future__ import annotations

import re
from typing import Any

from ..core.config import Settings
from ..memory_lifecycle.store import LifecycleStore
from .models import DistributedRetrievalResult
from .registry import DistributedMemoryRegistry

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*|\d+")


class DistributedRetrieval:
    def __init__(
        self, registry: DistributedMemoryRegistry, settings: Settings | None = None
    ) -> None:
        self.registry = registry
        self.store = registry.store
        self.settings = settings or Settings()
        self.calls = 0

    def search(
        self,
        query: str,
        requester_agent_id: str,
        strategy: str | None = None,
        selected_agents: list[str] | None = None,
        top_k: int = 8,
    ) -> list[DistributedRetrievalResult]:
        strategy = strategy or self.settings.distributed_retrieval_strategy
        self.calls += 1
        self.registry.events.emit(
            "DISTRIBUTED_RETRIEVAL_STARTED",
            {"query": query[:120], "agent": requester_agent_id, "strategy": strategy},
        )
        terms = {t.lower() for t in _TOKEN_RE.findall(query)}
        results: list[DistributedRetrievalResult] = []
        seen: set[str] = set()
        for row in self.store.rows("dist_memories", limit=5000):
            namespace = self.registry.get_namespace(row["namespace_id"])
            if namespace is None:
                continue
            owner = row["owner_agent_id"]
            if strategy == "local_only" and owner != requester_agent_id:
                continue
            if strategy == "selected_agent" and owner not in (selected_agents or []):
                continue
            if strategy == "shared" and namespace.scope == "private_agent" and owner != requester_agent_id:
                continue
            if strategy == "multi_namespace" and namespace.scope == "private_agent" and owner != requester_agent_id:
                allowed, _ = self.registry.governance.authorize(
                    requester_agent_id, row["memory_id"], "read"
                )
                if not allowed:
                    continue
            if strategy not in {"local_only", "shared", "selected_agent", "multi_namespace", "hybrid"}:
                continue
            allowed, reason = self.registry.governance.authorize(
                requester_agent_id, row["memory_id"], "read"
            )
            if not allowed:
                continue
            text = f"{row['semantic_descriptor']} {row['content_reference']}".lower()
            overlap = sum(1 for term in terms if term in text)
            if not overlap:
                continue
            if row["memory_id"] in seen:
                continue
            seen.add(row["memory_id"])
            signals = {
                "lexical": overlap / max(1, len(terms)),
                "freshness": 1.0 if row["sync_state"] == "SYNCED" else 0.5,
                "confidence": float(row["confidence"]),
            }
            score = 0.7 * signals["lexical"] + 0.2 * signals["freshness"] + 0.1 * signals["confidence"]
            results.append(
                DistributedRetrievalResult(
                    memory_id=row["memory_id"], owner_agent_id=owner,
                    namespace_id=row["namespace_id"],
                    content_reference=row["content_reference"],
                    semantic_descriptor=row["semantic_descriptor"],
                    provenance=row.get("provenance", {}),
                    score=round(score, 6),
                    reason=f"strategy={strategy}; auth={reason}; signals={signals}",
                    strategy=strategy,
                )
            )
        results.sort(key=lambda r: (-r.score, r.memory_id))
        results = results[:top_k]
        self.registry.events.emit(
            "DISTRIBUTED_RETRIEVAL_COMPLETED",
            {"agent": requester_agent_id, "results": len(results)},
        )
        return results

    def statistics(self) -> dict[str, Any]:
        return {"calls": self.calls, "strategy": self.settings.distributed_retrieval_strategy}
