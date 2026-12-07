"""vLLM capability detection adapter (no undocumented internal manipulation)."""
from __future__ import annotations

from typing import Any

from ...core.config import Settings
from ...core.exceptions import BackendUnsupported
from ..cache_manifest import CacheManifest
from ..cache_types import CacheCapabilities, CompatibilityVerdict
from .base import KVCacheAdapter


class VLLMAdapter(KVCacheAdapter):
    name = "vllm"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self._vllm: Any = None
        self._version = "unavailable"
        self._error: str | None = None
        try:
            import vllm  # type: ignore

            self._vllm = vllm
            self._version = getattr(vllm, "__version__", "unknown")
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"

    def _require(self) -> Any:
        if self._vllm is None:
            raise BackendUnsupported(f"vLLM unavailable: {self._error}")
        return self._vllm

    def get_capabilities(self) -> CacheCapabilities:
        if self._vllm is None:
            return CacheCapabilities(
                runtime="vllm", runtime_version="unavailable",
                notes=[f"vLLM unavailable: {self._error}", "Native prefix caching not detected."],
            )
        vllm = self._vllm
        config_fields = getattr(vllm, "EngineArgs", None)
        has_prefix_flag = config_fields is not None and hasattr(
            getattr(config_fields, "__dataclass_fields__", {}), "get"
        )
        enable_prefix = bool(
            getattr(config_fields, "__dataclass_fields__", {}).get("enable_prefix_caching")
        ) if has_prefix_flag else False
        return CacheCapabilities(
            runtime="vllm",
            runtime_version=self._version,
            gpu_cache_access=True,
            cpu_offloading=hasattr(vllm, "CacheConfig"),
            nvme_offloading=False,
            prefix_reuse=enable_prefix,
            arbitrary_block_relocation=False,
            attention_inspection=False,
            cache_export="unsupported",
            cache_import="unsupported",
            notes=[
                "Uses documented vLLM configuration/connectors only.",
                "Automatic prefix caching availability checked from EngineArgs.",
                "No private scheduler internals are accessed.",
            ],
        )

    def get_runtime_metadata(self) -> dict[str, Any]:
        self._require()
        return {
            "runtime": "vllm", "version": self._version,
            "capabilities": self.get_capabilities().to_dict(),
        }

    def prefill(self, token_ids: list[int], manifest: CacheManifest, cache_key: str, **_: Any) -> dict[str, Any]:
        raise BackendUnsupported("Use the vLLM engine's native request path; no direct prefill API is exposed.")

    def lookup_prefix(self, cache_key: str) -> Any | None:
        self._require()
        return None

    def restore_cache(self, cache_key: str) -> Any | None:
        raise BackendUnsupported("vLLM cache restoration must use a documented connector.")

    def offload_cache(self, cache_key: str, tier: str) -> bool:
        raise BackendUnsupported("No documented direct offload operation is used by this adapter.")

    def release_cache(self, cache_key: str) -> bool:
        raise BackendUnsupported("Runtime owns its cache blocks; release through the engine.")

    def get_cache_stats(self) -> dict[str, Any]:
        return {"runtime": "vllm", "version": self._version, "native_stats": "engine-owned"}

    def validate_cache(self, cache_key: str, manifest: CacheManifest) -> CompatibilityVerdict:
        raise BackendUnsupported("vLLM cache validation requires engine-native metadata.")

    def synchronize(self) -> None:
        return None

    def shutdown(self) -> None:
        return None
