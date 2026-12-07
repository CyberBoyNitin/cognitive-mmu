"""Optional LMCache integration adapter with version-aware detection."""
from __future__ import annotations

from typing import Any

from ...core.config import Settings
from ...core.exceptions import BackendUnsupported
from ..cache_manifest import CacheManifest
from ..cache_types import CacheCapabilities, CompatibilityVerdict
from .base import KVCacheAdapter


class LMCacheAdapter(KVCacheAdapter):
    name = "lmcache"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self._module: Any = None
        self._version = "unavailable"
        self._error: str | None = None
        for module_name in ("lmcache", "lmcache.integration.vllm"):
            try:
                module = __import__(module_name, fromlist=["*"])
                self._module = module
                self._version = getattr(module, "__version__", "unknown")
                break
            except Exception as exc:
                self._error = f"{type(exc).__name__}: {exc}"

    def _require(self) -> Any:
        if self._module is None:
            raise BackendUnsupported(f"LMCache unavailable: {self._error}")
        return self._module

    def get_capabilities(self) -> CacheCapabilities:
        if self._module is None:
            return CacheCapabilities(
                runtime="lmcache", runtime_version="unavailable",
                notes=[f"LMCache unavailable: {self._error}"],
            )
        return CacheCapabilities(
            runtime="lmcache",
            runtime_version=self._version,
            gpu_cache_access=False,
            cpu_offloading=hasattr(self._module, "LMCacheEngine"),
            nvme_offloading=False,
            prefix_reuse=True,
            arbitrary_block_relocation=False,
            attention_inspection=False,
            cache_export="runtime_managed",
            cache_import="runtime_managed",
            notes=[
                "Physical cache transfers remain owned by LMCache.",
                "Version-specific integration must be verified before enabling.",
            ],
        )

    def get_runtime_metadata(self) -> dict[str, Any]:
        self._require()
        return {"runtime": "lmcache", "version": self._version}

    def prefill(self, token_ids: list[int], manifest: CacheManifest, cache_key: str, **_: Any) -> dict[str, Any]:
        raise BackendUnsupported("LMCache operates through the inference engine, not a direct prefill API.")

    def lookup_prefix(self, cache_key: str) -> Any | None:
        self._require()
        return None

    def restore_cache(self, cache_key: str) -> Any | None:
        raise BackendUnsupported("Use the configured LMCache connector for restoration.")

    def offload_cache(self, cache_key: str, tier: str) -> bool:
        raise BackendUnsupported("Physical offloading is owned by LMCache.")

    def release_cache(self, cache_key: str) -> bool:
        raise BackendUnsupported("Cache lifetime is owned by LMCache.")

    def get_cache_stats(self) -> dict[str, Any]:
        return {"runtime": "lmcache", "version": self._version}

    def validate_cache(self, cache_key: str, manifest: CacheManifest) -> CompatibilityVerdict:
        raise BackendUnsupported("LMCache metadata must be validated by its own engine.")

    def synchronize(self) -> None:
        return None

    def shutdown(self) -> None:
        return None
