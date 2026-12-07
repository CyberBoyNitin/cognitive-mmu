"""KV-cache prefetch admission: compatibility first, benefit second."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from ...core.config import Settings
from ..cache_types import CompatibilityVerdict

_MODES = {"disabled", "conservative", "aggressive"}


@dataclass
class KVAdmissionDecision:
    admitted: bool
    reason: str
    score: float
    components: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "admitted": self.admitted, "reason": self.reason,
            "score": round(self.score, 6),
            "components": {k: round(v, 6) for k, v in self.components.items()},
        }


class CacheAdmissionController:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.mode = self.settings.kv_prefetch_mode
        if self.mode not in _MODES:
            raise ValueError(f"Invalid kv_prefetch_mode: {self.mode}")
        self._last_seen: dict[tuple[str, str], float] = {}
        self.cooldown_until = 0.0
        self.stats = {"admitted": 0, "rejected": 0, "duplicate": 0}

    def set_mode(self, mode: str) -> None:
        if mode not in _MODES:
            raise ValueError(f"Invalid kv_prefetch_mode: {mode}")
        self.mode = mode

    def evaluate(
        self,
        *,
        cache_address: str,
        session_id: str,
        tenant_id: str,
        compatibility: CompatibilityVerdict,
        benefit: float,
        available_bytes: int,
        required_bytes: int,
        context: dict[str, Any] | None = None,
    ) -> KVAdmissionDecision:
        components = {
            "benefit": max(0.0, min(1.0, benefit)),
            "compatibility": 1.0 if compatibility.reusable else 0.0,
            "capacity": 1.0 if available_bytes >= required_bytes else 0.0,
        }
        if self.mode == "disabled" or not self.settings.kv_prefetch_enabled:
            return self._reject("kv_prefetch_disabled", components)
        if not compatibility.reusable:
            return self._reject("incompatible_cache", components)
        if tenant_id != self.settings.kv_cache_namespace:
            return self._reject("tenant_namespace_mismatch", components)
        if not self.settings.kv_allow_cross_session_reuse and session_id:
            active_session = (context or {}).get("session_id", session_id)
            if session_id != active_session:
                return self._reject("cross_session_reuse_disabled", components)
        if time.time() < self.cooldown_until:
            return self._reject("prefetch_cooldown", components)
        key = (session_id, cache_address)
        if key in self._last_seen and time.time() - self._last_seen[key] < 5.0:
            self.stats["duplicate"] += 1
            return self._reject("duplicate_prefetch", components)
        if available_bytes < required_bytes:
            return self._reject("insufficient_capacity", components)
        threshold = 0.75 if self.mode == "conservative" else 0.45
        score = (
            0.6 * components["benefit"] + 0.25 * components["compatibility"]
            + 0.15 * components["capacity"]
        )
        if score < threshold:
            return self._reject("below_threshold", components)
        self._last_seen[key] = time.time()
        self.stats["admitted"] += 1
        return KVAdmissionDecision(True, "admitted", score, components)

    def _reject(self, reason: str, components: dict[str, float]) -> KVAdmissionDecision:
        self.stats["rejected"] += 1
        return KVAdmissionDecision(False, reason, 0.0, components)

    def trigger_cooldown(self, seconds: float) -> None:
        self.cooldown_until = time.time() + seconds

    def get_statistics(self) -> dict[str, Any]:
        return {
            **self.stats, "mode": self.mode,
            "enabled": self.settings.kv_prefetch_enabled,
            "cooldown_active": time.time() < self.cooldown_until,
        }
