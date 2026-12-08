"""Cognitive Memory Controller — central coordinator for governed memory (v0.4)."""
from __future__ import annotations

import time
from typing import Any, Callable

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.agent_memory import AgentMemory
from ..memory_lifecycle.conflict_resolution import ConflictResolution
from ..memory_lifecycle.consolidation import MemoryConsolidationEngine
from ..memory_lifecycle.consolidation_policy import ConsolidationPolicy
from ..memory_lifecycle.episodic_memory import EpisodicMemory
from ..memory_lifecycle.event_store import EventStore
from ..memory_lifecycle.forgetting import SelectiveForgetting
from ..memory_lifecycle.governance import GovernanceEngine
from ..memory_lifecycle.llm_proposer import LLMConsolidationProposer
from ..memory_lifecycle.memory_lineage import MemoryLineage
from ..memory_lifecycle.policy_optimizer import PolicyOptimizer
from ..memory_lifecycle.promotion import PromotionController
from ..memory_lifecycle.procedural_memory import ProceduralMemory
from ..memory_lifecycle.retrieval_v3 import MemoryRetrievalV3
from ..memory_lifecycle.semantic_memory import SemanticMemoryV2
from ..memory_lifecycle.session_manager import SessionManager
from ..memory_lifecycle.snapshots import MemorySnapshots
from ..memory_lifecycle.store import LifecycleStore


class CognitiveMemoryController:
    """Delegates memory work to specialized modules and enforces boundaries."""

    def __init__(
        self,
        store: LifecycleStore,
        settings: Settings | None = None,
        semantic_manager: Any = None,
        kv_manager: Any = None,
    ) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.semantic_manager = semantic_manager
        self.kv_manager = kv_manager
        self.session_id = ""
        self.task_id = ""
        self.agent_id = "agent"

        self.events = EventStore(store, self.settings)
        self.episodic = EpisodicMemory(store, self.settings)
        self.semantic = SemanticMemoryV2(store, self.settings)
        self.procedural = ProceduralMemory(store, self.settings)
        self.governance = GovernanceEngine(store, self.settings)
        self.promotion = PromotionController(store, self.settings)
        self.policy = ConsolidationPolicy(self.settings)
        self.optimizer = PolicyOptimizer(store, self.settings)
        self.conflict = ConflictResolution(store, self.semantic, self.settings)
        self.lineage = MemoryLineage(store, self.settings)
        self.forgetting = SelectiveForgetting(store, self.settings)
        self.retrieval = MemoryRetrievalV3(
            store, self.settings,
            hybrid=getattr(semantic_manager, "hybrid", None),
            page_graph=getattr(semantic_manager, "page_graph", None),
        )
        self.sessions = SessionManager(store, self.events, self.episodic, self.settings)
        self.agents = AgentMemory(store, self.settings, self.governance)
        self.snapshots = MemorySnapshots(store, self.settings)
        self.proposer = (
            LLMConsolidationProposer(self.settings)
            if self.settings.enable_llm_consolidation else None
        )
        self.consolidation = MemoryConsolidationEngine(
            store, self.settings, self.policy, self.governance, self.promotion,
            self.semantic, self.procedural, self.episodic, self.proposer,
        )

    def bind_session(self, session_id: str, task_id: str = "", agent_id: str = "agent") -> None:
        self.session_id = session_id
        self.task_id = task_id
        self.agent_id = agent_id

    # -- event / experience ingestion --------------------------------------
    def ingest_event(
        self,
        event_type: str,
        content: str,
        *,
        task_id: str | None = None,
        source_reference: str = "",
        privacy_class: str = "internal",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        event = self.events.append_event(
            event_type, content, self.session_id, task_id or self.task_id,
            agent_id=self.agent_id, source_reference=source_reference,
            privacy_class=privacy_class, metadata=metadata,
        )
        return event.to_dict()

    def record_experience(
        self,
        objective: str,
        outcome: str,
        success: bool,
        lessons: str = "",
        task_id: str | None = None,
    ) -> dict[str, Any] | None:
        events = self.events.get_task_events(task_id or self.task_id)
        if not events:
            return None
        episode = self.episodic.create_episode(
            events, self.session_id, task_id or self.task_id, objective,
            outcome=outcome, success=success, lessons=lessons,
        )
        return episode.to_dict()

    # -- retrieval ----------------------------------------------------------
    def retrieve_memory(
        self,
        query: str,
        memory_types: list[str] | None = None,
        top_k: int = 8,
        **filters: Any,
    ) -> list[dict[str, Any]]:
        started = time.perf_counter()
        selected = memory_types or ["SEMANTIC_FACT", "EPISODIC", "PROCEDURAL"]
        results: list[dict[str, Any]] = []
        if "SEMANTIC_FACT" in selected:
            results.extend(
                r.to_dict() for r in self.retrieval.retrieve_semantic_facts(query, top_k, **filters)
            )
        if "EPISODIC" in selected:
            results.extend(
                r.to_dict() for r in self.retrieval.retrieve_episodes(query, top_k, **filters)
            )
        if "PROCEDURAL" in selected:
            results.extend(
                r.to_dict() for r in self.retrieval.retrieve_procedures(query, top_k, **filters)
            )
        results.sort(key=lambda r: (-r["score"], r["memory_id"]))
        self.events.append_event(
            "MEMORY_RETRIEVED", query, self.session_id, self.task_id,
            metadata={"count": len(results), "latency_ms": (time.perf_counter() - started) * 1000},
        )
        return results[:top_k]

    # -- consolidation / promotion -----------------------------------------
    def consolidate_memory(
        self, task_id: str | None = None, trigger: str = "task_completion"
    ) -> list[dict[str, Any]]:
        return self.consolidation.run(task_id or self.task_id, trigger=trigger)

    def approve_memory(self, candidate_id: str, memory_id: str = "") -> bool:
        updated = self.store.update(
            "consolidation_candidates", "candidate_id", candidate_id,
            decision="APPROVED", reviewed_at=utc_now(),
        )
        if updated and memory_id:
            self.promotion.transition(memory_id, "ACTIVE", f"approved via {candidate_id}")
        self.store.audit(
            "CONSOLIDATION_APPROVED",
            {"candidate_id": candidate_id, "memory_id": memory_id}, utc_now(),
        )
        return updated

    def reject_memory(self, candidate_id: str, reason: str) -> bool:
        return self.consolidation.reject(candidate_id, reason)

    # -- mutation / conflict ------------------------------------------------
    def update_memory(self, memory_id: str, **fields: Any) -> bool:
        allowed = {
            "statement", "object", "evidence_status", "valid_from", "valid_until",
            "lifecycle_state", "privacy_class", "summary", "outcome", "lessons",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if "summary" in updates or "lessons" in updates or "outcome" in updates:
            return self.store.update("episodes", "episode_id", memory_id, **updates)
        return self.store.update("semantic_facts", "fact_id", memory_id, **updates)

    def resolve_conflict(self, fact_a: str, fact_b: str, action: str, reason: str) -> dict[str, Any]:
        return self.conflict.resolve_conflict(fact_a, fact_b, action, reason).to_dict()

    def archive_memory(self, memory_id: str, reason: str) -> bool:
        return self.forgetting.archive(memory_id, reason)

    def forget_memory(
        self,
        memory_id: str,
        reason: str = "",
        *,
        on_kv_invalidation: Callable[[list[str]], None] | None = None,
    ) -> bool:
        dependents = [
            dep for dep in self.lineage.get_dependents(memory_id)
            if self.store.get("memory_states", "memory_id", dep) is not None
        ]
        return self.forgetting.delete(
            memory_id, dependents=dependents,
            on_kv_invalidation=on_kv_invalidation, reason=reason,
        )

    def restore_memory(self, memory_id: str, state: str = "ACTIVE") -> bool:
        return self.forgetting.restore(memory_id, state)

    # -- observability ------------------------------------------------------
    def get_cognitive_state(self) -> dict[str, Any]:
        context = None
        if self.semantic_manager is not None:
            snapshot = getattr(self.semantic_manager, "last_context", None)
            context = {
                "total_tokens": snapshot.total_tokens if snapshot else 0,
                "budget": snapshot.budget if snapshot else self.settings.max_l1_tokens,
                "included_pages": list(snapshot.included_page_ids) if snapshot else [],
            }
        execution = (
            {
                "runtime": self.kv_manager.selection.selected,
                "objects": len(self.kv_manager.registry.list_objects()),
                "tiers": {
                    tier.value: backend.count()
                    for tier, backend in self.kv_manager.storages.items()
                },
            }
            if self.kv_manager is not None
            else {"enabled": False}
        )
        return {
            "timestamp": utc_now(),
            "session_id": self.session_id,
            "task_id": self.task_id,
            "working_memory": context or {"enabled": False},
            "episodic_memory": {
                "enabled": self.settings.enable_episodic_memory,
                "total": len(self.episodic.list_episodes(limit=10000)),
                "recent": self.episodic.list_episodes(limit=5),
            },
            "semantic_memory": {
                "total": len(self.semantic.list_facts()),
                "verified": len(self.semantic.list_facts(evidence_status="SOURCE_VERIFIED")),
                "superseded": len(self.semantic.list_facts(lifecycle_state="SUPERSEDED")),
            },
            "procedural_memory": {
                "total": len(self.procedural.list_procedures()),
                "validated": len(self.procedural.list_procedures("VALIDATED")),
            },
            "execution_memory": execution,
        }

    def get_memory_health(self) -> dict[str, Any]:
        return {
            "governance": self.governance.statistics(),
            "consolidation": self.consolidation.statistics(),
            "optimizer": self.optimizer.statistics(),
            "retrieval_calls": self.retrieval.calls,
            "conflicts": len(self.conflict.get_conflict_history()),
            "snapshots": len(self.store.rows("snapshots", limit=10000)),
            "kv_enabled": self.kv_manager is not None,
        }

    def format_status(self) -> str:
        state = self.get_cognitive_state()
        health = self.get_memory_health()
        wm = state["working_memory"]
        return "\n".join(
            [
                "COGNITIVE MMU v0.4",
                "",
                "WORKING MEMORY",
                f"  Active context tokens: {wm.get('total_tokens', 0)} / {wm.get('budget', 0)}",
                f"  Current task: {state['task_id'] or '(none)'}",
                f"  Active pages: {', '.join(wm.get('included_pages', [])) or '(none)'}",
                "",
                "EPISODIC MEMORY",
                f"  Total episodes: {state['episodic_memory']['total']}",
                "",
                "SEMANTIC MEMORY",
                f"  Verified facts: {state['semantic_memory']['verified']}",
                f"  Superseded facts: {state['semantic_memory']['superseded']}",
                "",
                "PROCEDURAL MEMORY",
                f"  Validated procedures: {state['procedural_memory']['validated']}",
                "",
                "GOVERNANCE",
                f"  Approved: {health['governance']['approved']}",
                f"  Rejected: {health['governance']['rejected']}",
                f"  Quarantined: {health['governance']['quarantined']}",
                f"  Denied: {health['governance']['denied']}",
            ]
        )
