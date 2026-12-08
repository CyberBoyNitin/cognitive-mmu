"""Memory consolidation: governed conversion of experience into durable state."""
from __future__ import annotations

from collections import Counter
from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from .consolidation_policy import ConsolidationDecision, ConsolidationPolicy
from .episodic_memory import EpisodicMemory
from .governance import GovernanceEngine
from .promotion import PromotionController
from .procedural_memory import ProceduralMemory
from .semantic_memory import SemanticMemoryV2
from .store import LifecycleStore

OUTPUT_TYPES = {
    "RAW_EVENT", "EPISODIC_SUMMARY", "SEMANTIC_FACT", "PROCEDURAL_SKILL",
    "TEMPORARY_CONTEXT", "REJECTED_CANDIDATE",
}


class MemoryConsolidationEngine:
    def __init__(
        self,
        store: LifecycleStore,
        settings: Settings | None = None,
        policy: ConsolidationPolicy | None = None,
        governance: GovernanceEngine | None = None,
        promotion: PromotionController | None = None,
        semantic: SemanticMemoryV2 | None = None,
        procedural: ProceduralMemory | None = None,
        episodic: EpisodicMemory | None = None,
        proposer: Any = None,
    ) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.policy = policy or ConsolidationPolicy(self.settings)
        self.governance = governance or GovernanceEngine(store, self.settings)
        self.promotion = promotion or PromotionController(store, self.settings)
        self.semantic = semantic or SemanticMemoryV2(store, self.settings)
        self.procedural = procedural or ProceduralMemory(store, self.settings)
        self.episodic = episodic or EpisodicMemory(store, self.settings)
        self.proposer = proposer
        self.stats: dict[str, int] = {
            "triggered": 0, "candidates": 0, "approved": 0, "rejected": 0,
            "llm_proposals": 0, "llm_prompt_tokens": 0, "llm_completion_tokens": 0,
        }

    def _recurrence(self, episodes: list[dict[str, Any]]) -> float:
        entities = Counter(
            entity for episode in episodes for entity in episode.get("entities", [])
        )
        if not entities:
            return 0.0
        repeated = sum(1 for count in entities.values() if count >= 2)
        return min(1.0, repeated / max(1, len(entities)))

    def _signals(
        self, episode: dict[str, Any], episodes: list[dict[str, Any]]
    ) -> dict[str, float]:
        recurrence = self._recurrence(episodes)
        source_refs = episode.get("source_refs", [])
        success = bool(episode.get("success"))
        flags = self.governance.detect_poisoning(
            episode.get("summary", ""), "MODEL_INFERRED"
        )
        return {
            "evidence_strength": min(1.0, 0.3 + 0.3 * len(source_refs)),
            "recurrence": recurrence,
            "task_utility": 0.7 if episode.get("outcome") else 0.3,
            "successful_reuse": 0.8 if success else 0.1,
            "novelty": 0.5,
            "contradiction_risk": 0.8 if flags else 0.1,
            "staleness": 0.1,
            "storage_cost": 0.2,
            "privacy_risk": 0.7 if episode.get("privacy_class") == "sensitive" else 0.1,
        }

    def run(
        self,
        task_id: str,
        episode_id: str | None = None,
        trigger: str = "task_completion",
    ) -> list[dict[str, Any]]:
        if not self.settings.enable_consolidation:
            return []
        self.stats["triggered"] += 1
        self.store.audit(
            "CONSOLIDATION_TRIGGERED",
            {"task_id": task_id, "episode_id": episode_id, "trigger": trigger},
            utc_now(),
        )
        episodes = self.episodic.list_episodes(limit=1000)
        if episode_id:
            episodes = [e for e in episodes if e["episode_id"] == episode_id]
        else:
            episodes = [e for e in episodes if e.get("task_id") == task_id]
        results: list[dict[str, Any]] = []
        for episode in episodes:
            signals = self._signals(episode, episodes)
            candidates = [
                {
                    "proposed_type": "EPISODIC_SUMMARY",
                    "content": {"summary": episode.get("summary", "")},
                    "source_refs": episode.get("event_ids", []),
                    "source_type": "MODEL_INFERRED",
                }
            ]
            if signals["recurrence"] >= 0.4 and episode.get("lessons"):
                candidates.append(
                    {
                        "proposed_type": "SEMANTIC_FACT",
                        "content": {
                            "subject": ", ".join(episode.get("entities", [])[:2]) or "task",
                            "predicate": "learned_from_episode",
                            "object": episode.get("lessons", "")[:200],
                        },
                        "source_refs": episode.get("event_ids", []),
                        "source_type": "MODEL_INFERRED",
                    }
                )
            if episode.get("success") and signals["successful_reuse"] >= 0.7:
                steps = [
                    step.strip() for step in str(episode.get("lessons", "")).split(";")
                    if step.strip()
                ]
                if steps:
                    candidates.append(
                        {
                            "proposed_type": "PROCEDURAL_SKILL",
                            "content": {
                                "name": episode.get("objective", "reusable procedure")[:80],
                                "steps": steps,
                                "supporting_episodes": [episode["episode_id"]],
                            },
                            "source_refs": episode.get("event_ids", []),
                            "source_type": "MODEL_INFERRED",
                        }
                    )
            if (
                self.proposer is not None
                and trigger in {"explicit", "explicit_llm", "scheduled", "recurrence"}
            ):
                proposal = self.proposer.propose(episode)
                if proposal is not None:
                    self.stats["llm_proposals"] += 1
                    self.stats["llm_prompt_tokens"] += proposal.prompt_tokens
                    self.stats["llm_completion_tokens"] += proposal.completion_tokens
                    candidates.append(
                        {
                            "proposed_type": proposal.proposed_type,
                            "content": proposal.content,
                            "source_refs": proposal.source_refs,
                            "source_type": proposal.source_type,
                        }
                    )
            for candidate in candidates:
                results.append(self._process(episode, candidate, signals))
        return results

    def _process(
        self,
        episode: dict[str, Any],
        proposal: dict[str, Any],
        signals: dict[str, float],
    ) -> dict[str, Any]:
        self.stats["candidates"] += 1
        policy: ConsolidationDecision = self.policy.evaluate(proposal, signals)
        provenance_ok, provenance_reason = self.governance.check_provenance(
            proposal.get("source_refs", []), proposal.get("source_type", "MODEL_INFERRED")
        )
        passed, gates = self.promotion.evaluate(
            {
                "source_refs": proposal.get("source_refs", []),
                "source_type": proposal.get("source_type", "MODEL_INFERRED"),
            },
            {
                "evidence": signals["evidence_strength"] > 0.2,
                "utility": policy.utility,
                "scope": True,
                "reversible": True,
                "high_risk": proposal["proposed_type"] == "PROCEDURAL_SKILL",
                "approved": False,
            },
        )
        candidate_id = f"CND_{self.store.next_sequence('consolidation'):06d}"
        poison_flags = self.governance.detect_poisoning(
            str(proposal.get("content", {})), proposal.get("source_type", "MODEL_INFERRED")
        )
        approved = policy.approved and provenance_ok and passed and not poison_flags
        reason = (
            f"policy={policy.reason}; provenance={provenance_reason}; "
            f"gates={','.join(g.gate for g in gates if not g.passed) or 'all_passed'}"
        )
        self.store.insert(
            "consolidation_candidates",
            candidate_id=candidate_id,
            source_event_ids_json=proposal.get("source_refs", []),
            episode_id=episode["episode_id"],
            proposed_type=proposal["proposed_type"],
            content_json=proposal["content"],
            signals_json=signals,
            utility=policy.utility,
            decision="APPROVED" if approved else "REJECTED",
            reason=reason,
            policy_version=self.policy.version,
            created_at=utc_now(),
            reviewed_at=utc_now(),
        )
        if poison_flags:
            self.promotion.set_state(candidate_id, "CONSOLIDATION_CANDIDATE", "QUARANTINED")
            self.governance.quarantine(candidate_id, "poisoning_flags:" + ",".join(poison_flags))
            reason += "; poisoning=" + ",".join(poison_flags)
        self.store.audit(
            "CONSOLIDATION_APPROVED" if approved else "CONSOLIDATION_REJECTED",
            {
                "candidate_id": candidate_id, "type": proposal["proposed_type"],
                "utility": policy.utility, "reason": reason,
            },
            utc_now(),
        )
        if approved:
            self.stats["approved"] += 1
            memory_id = self._materialize(candidate_id, proposal, episode)
        else:
            self.stats["rejected"] += 1
            memory_id = ""
        return {
            "candidate_id": candidate_id,
            "proposed_type": proposal["proposed_type"],
            "approved": approved,
            "utility": policy.utility,
            "reason": reason,
            "memory_id": memory_id,
        }

    def _materialize(
        self, candidate_id: str, proposal: dict[str, Any], episode: dict[str, Any]
    ) -> str:
        output_type = proposal["proposed_type"]
        content = proposal["content"]
        if output_type == "SEMANTIC_FACT":
            fact = self.semantic.create_fact(
                subject=content["subject"], predicate=content["predicate"],
                obj=content["object"], evidence_status="SOURCE_UNVERIFIED",
                source_type="MODEL_INFERRED",
                supporting_event_ids=proposal.get("source_refs", []),
                scope=episode.get("scope", "session"),
            )
            self.promotion.set_state(fact.fact_id, "SEMANTIC_FACT", "CANDIDATE")
            for target in ("VALIDATED", "APPROVED", "CONSOLIDATED", "ACTIVE"):
                self.promotion.transition(fact.fact_id, target, "consolidation approval")
            return fact.fact_id
        if output_type == "PROCEDURAL_SKILL":
            procedure = self.procedural.create_procedure(
                name=content["name"], steps=content["steps"],
                purpose=episode.get("objective", ""),
                supporting_episodes=content.get("supporting_episodes", []),
            )
            self.promotion.set_state(procedure.procedure_id, "PROCEDURE", "CANDIDATE")
            for target in ("VALIDATED", "APPROVED", "CONSOLIDATED", "ACTIVE"):
                self.promotion.transition(procedure.procedure_id, target, "consolidation approval")
            return procedure.procedure_id
        self.promotion.set_state(candidate_id, "EPISODIC_SUMMARY", "OBSERVED")
        for target in ("CANDIDATE", "VALIDATED", "APPROVED", "CONSOLIDATED", "ACTIVE"):
            self.promotion.transition(candidate_id, target, "consolidation approval")
        return candidate_id

    def candidates(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.store.rows("consolidation_candidates", order="created_at DESC", limit=limit)

    def reject(self, candidate_id: str, reason: str) -> bool:
        updated = self.store.update(
            "consolidation_candidates", "candidate_id", candidate_id,
            decision="REJECTED", reason=reason, reviewed_at=utc_now(),
        )
        if updated:
            self.store.audit("CONSOLIDATION_REJECTED", {"candidate_id": candidate_id, "reason": reason}, utc_now())
        return updated

    def statistics(self) -> dict[str, Any]:
        return {**self.stats, "policy": self.policy.statistics()}
