"""Explicit compatibility validation; no shape-only or similarity-based reuse."""
from __future__ import annotations

from typing import Any

from ..core.config import Settings
from .cache_manifest import CacheManifest
from .cache_types import CompatibilityResult, CompatibilityVerdict


class CompatibilityValidator:
    """Validates a cached manifest against the active runtime manifest."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.supported_conversions: set[str] = set()  # none tested in v0.3

    def validate(
        self,
        cached: CacheManifest,
        active: CacheManifest,
        *,
        namespace: str | None = None,
        runtime_supported: bool = True,
    ) -> CompatibilityVerdict:
        if not runtime_supported:
            return CompatibilityVerdict(
                CompatibilityResult.BACKEND_UNSUPPORTED,
                ["selected backend does not support this cache operation"],
            )
        if self.settings.kv_experimental_position_transforms:
            return CompatibilityVerdict(
                CompatibilityResult.BACKEND_UNSUPPORTED,
                ["experimental position transforms are not validated in v0.3"],
            )
        result, reasons = cached.check_against(
            active,
            require_exact=self.settings.kv_require_exact_compatibility,
            allow_cross_session=self.settings.kv_allow_cross_session_reuse,
            namespace=namespace or self.settings.kv_cache_namespace,
        )
        if result is CompatibilityResult.POSITION_INCOMPATIBLE:
            reasons.append("RoPE/position identity mismatch; recompute prefill")
        if result is CompatibilityResult.SUPPORTED_CONVERSION:
            key = f"{cached.cache_format_version}->{active.cache_format_version}"
            if key not in self.supported_conversions:
                return CompatibilityVerdict(
                    CompatibilityResult.VERSION_INCOMPATIBLE,
                    ["no explicitly supported conversion for this cache version"],
                )
        return CompatibilityVerdict(result, reasons)

    def describe(self) -> dict[str, Any]:
        return {
            "require_exact": self.settings.kv_require_exact_compatibility,
            "allow_cross_session": self.settings.kv_allow_cross_session_reuse,
            "experimental_position_transforms": self.settings.kv_experimental_position_transforms,
            "supported_conversions": sorted(self.supported_conversions),
            "policy": "Unvalidated compatibility always falls back to prefill recomputation.",
        }
