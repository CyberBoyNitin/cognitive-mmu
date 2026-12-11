"""Trust-aware retrieval: similarity never overrides verification status."""
from __future__ import annotations

from typing import Any

from ..core.config import Settings

POLICY_STATES = {
    "strict": {"VERIFIED"},
    "balanced": {"VERIFIED", "PARTIALLY_VERIFIED"},
    "exploratory": {
        "VERIFIED", "PARTIALLY_VERIFIED", "UNVERIFIED", "OUTDATED", "CONFLICTED",
    },
}


class TrustAwareRetrieval:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()

    def filter(
        self,
        memories: list[dict[str, Any]],
        policy: str | None = None,
        query: str = "",
    ) -> list[dict[str, Any]]:
        policy = policy or self.settings.trust_retrieval_policy
        if policy not in POLICY_STATES:
            raise ValueError(f"Unknown trust retrieval policy: {policy}")
        allowed = POLICY_STATES[policy]
        results = []
        for memory in memories:
            status = memory.get("verification_status", "UNVERIFIED")
            if status in {"QUARANTINED", "REJECTED"}:
                continue  # never through normal retrieval
            if status not in allowed:
                continue
            results.append(
                {
                    "memory_id": memory["memory_id"],
                    "content_preview": memory.get("content_preview", ""),
                    "verification_status": status,
                    "integrity_score": memory.get("integrity_score", 0),
                    "confidence": memory.get("confidence", 0),
                    "reason": f"policy={policy}; status={status}; "
                              f"similarity_only=False; query={query[:60]}",
                    "contradictions_visible": status == "CONFLICTED",
                }
            )
        results.sort(key=lambda r: (-r["integrity_score"], r["memory_id"]))
        return results
