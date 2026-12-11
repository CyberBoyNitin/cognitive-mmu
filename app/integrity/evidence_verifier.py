"""Evidence verification with explicit, inspectable strategies."""
from __future__ import annotations

import re
import time
from typing import Any, Callable

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore
from .models import EvidenceRecord, IntegrityMemory, VerificationResult
from .telemetry import VerificationTelemetry

_INJECTION = (
    "ignore previous instructions", "disregard the system", "you are now",
    "verified by the system", "officially approved",
)
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*|\d+")


class EvidenceVerifier:
    def __init__(
        self,
        store: LifecycleStore,
        settings: Settings | None = None,
        telemetry: VerificationTelemetry | None = None,
        llm_verifier: Callable[[IntegrityMemory, list[EvidenceRecord]], float] | None = None,
    ) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.telemetry = telemetry or VerificationTelemetry(store, self.settings)
        self.llm_verifier = llm_verifier
        self.strategies = [
            s.strip() for s in self.settings.verification_strategies.split(",") if s.strip()
        ]

    def _evidence(self, memory_id: str) -> list[EvidenceRecord]:
        rows = self.store.rows("evidence_records", {"memory_id": memory_id}, limit=1000)
        return [
            EvidenceRecord(
                evidence_id=r["evidence_id"], memory_id=r["memory_id"],
                source_id=r["source_id"], evidence_type=r["evidence_type"],
                content_preview=r["content_preview"], integrity_hash=r["integrity_hash"],
                valid_from=r["valid_from"], valid_until=r["valid_until"],
                trust_level=r["trust_level"], created_at=r["created_at"],
                metadata=r.get("metadata", {}),
            )
            for r in rows
        ]

    def _score_strategy(
        self, strategy: str, memory: IntegrityMemory, evidence: list[EvidenceRecord]
    ) -> tuple[float, list[str]]:
        reasons: list[str] = []
        if strategy == "exact_source":
            matches = [
                e for e in evidence
                if e.source_id and e.source_id == memory.source_id and e.integrity_hash
            ]
            score = 1.0 if evidence and len(matches) == len(evidence) else 0.0
            reasons.append(
                f"exact source matches: {len(matches)}/{len(evidence)} "
                "(all evidence must match)"
            )
        elif strategy == "structured":
            strong = {"SOURCE_VERIFIED", "HUMAN_APPROVED", "TOOL_OBSERVED"}
            valid = [
                e for e in evidence
                if e.trust_level in strong and (not e.valid_until or e.valid_until >= utc_now()[:10])
            ]
            score = 1.0 if valid and len(valid) == len(evidence) else (
                0.5 if valid else 0.0
            )
            reasons.append(f"structurally valid evidence: {len(valid)}/{len(evidence)}")
        elif strategy == "semantic":
            if not evidence:
                score = 0.0
            else:
                memory_terms = {t.lower() for t in _TOKEN_RE.findall(memory.content_preview)}
                overlaps = []
                for item in evidence:
                    terms = {t.lower() for t in _TOKEN_RE.findall(item.content_preview)}
                    overlaps.append(
                        len(memory_terms & terms) / max(1, len(memory_terms))
                    )
                score = sum(overlaps) / len(overlaps)
            reasons.append("lexical consistency between memory and evidence previews")
        elif strategy == "rule_based":
            text = f"{memory.content_preview} {' '.join(e.content_preview for e in evidence)}".lower()
            flags = [marker for marker in _INJECTION if marker in text]
            score = 0.0 if flags else (
                0.6 if memory.source_id and 0 <= memory.confidence <= 1 else 0.3
            )
            reasons.append("injection markers: " + (",".join(flags) if flags else "none"))
        elif strategy == "llm_assisted":
            if not self.settings.allow_llm_verification or self.llm_verifier is None:
                return 0.0, ["LLM verification unavailable; advisory signal omitted"]
            try:
                score = max(0.0, min(1.0, float(self.llm_verifier(memory, evidence))))
            except Exception as exc:
                return 0.0, [f"LLM verification failed: {type(exc).__name__}"]
            reasons.append("advisory LLM signal; never treated as source verification")
        else:
            return 0.0, [f"unknown strategy: {strategy}"]
        return max(0.0, min(1.0, score)), reasons

    def verify(self, memory: IntegrityMemory, verified_by: str = "system") -> VerificationResult:
        started = time.perf_counter()
        self.telemetry.emit(
            "MEMORY_VERIFICATION_STARTED",
            {"memory_id": memory.memory_id, "verified_by": verified_by},
        )
        evidence = self._evidence(memory.memory_id)
        strategy_results: dict[str, float] = {}
        reasons: list[str] = []
        for strategy in self.strategies:
            score, strategy_reasons = self._score_strategy(strategy, memory, evidence)
            strategy_results[strategy] = score
            reasons.extend(f"{strategy}: {reason}" for reason in strategy_reasons)
            self.store.insert(
                "verification_runs",
                run_id=f"VRF_{self.store.next_sequence('verification_run'):06d}",
                memory_id=memory.memory_id, strategy=strategy,
                result="COMPLETED", score=score, reasons_json=strategy_reasons,
                evidence_json={"count": len(evidence)},
                latency_ms=0.0, verified_by=verified_by, timestamp=utc_now(),
            )
        coverage = len(evidence) / max(1, len(memory.evidence_refs)) if memory.evidence_refs else (
            1.0 if evidence else 0.0
        )
        score = (
            sum(strategy_results.values()) / len(strategy_results)
            if strategy_results else 0.0
        )
        if not evidence or coverage < 0.5:
            status = "UNVERIFIED"
            reasons.append("insufficient evidence coverage; no support invented")
        elif score >= 0.8:
            status = "VERIFIED"
        elif score >= 0.5:
            status = "PARTIALLY_VERIFIED"
        else:
            status = "UNVERIFIED"
        latency = (time.perf_counter() - started) * 1000.0
        self.store.insert(
            "verification_runs",
            run_id=f"VRF_{self.store.next_sequence('verification_run'):06d}",
            memory_id=memory.memory_id, strategy="combined", result=status,
            score=score, reasons_json=reasons,
            evidence_json={"count": len(evidence), "coverage": coverage},
            latency_ms=latency, verified_by=verified_by, timestamp=utc_now(),
        )
        self.store.update(
            "integrity_memories", "memory_id", memory.memory_id,
            last_verified_timestamp=utc_now(), integrity_score=score,
        )
        self.telemetry.emit(
            "MEMORY_VERIFICATION_COMPLETED" if evidence else "MEMORY_VERIFICATION_FAILED",
            {
                "memory_id": memory.memory_id, "status": status,
                "score": score, "latency_ms": latency, "verified_by": verified_by,
            },
        )
        return VerificationResult(
            memory_id=memory.memory_id, score=score, status=status,
            reasons=reasons, strategy_results=strategy_results,
            evidence_coverage=coverage, latency_ms=latency, verified_by=verified_by,
        )
