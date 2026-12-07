"""Model-independent KV-cache adapter interface.

All runtime-specific operations pass through this interface. Unsupported
capabilities must be reported, never emulated silently.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..cache_manifest import CacheManifest
from ..cache_types import CacheCapabilities, CompatibilityVerdict


class KVCacheAdapter(ABC):
    name: str = "base"

    @abstractmethod
    def get_capabilities(self) -> CacheCapabilities:
        raise NotImplementedError

    @abstractmethod
    def get_runtime_metadata(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def prefill(
        self,
        token_ids: list[int],
        manifest: CacheManifest,
        cache_key: str,
        position_ids: list[int] | None = None,
        cached_state: Any = None,
    ) -> dict[str, Any]:
        """Run (or continue) prefill and return a record describing the state."""
        raise NotImplementedError

    @abstractmethod
    def lookup_prefix(self, cache_key: str) -> Any | None:
        raise NotImplementedError

    @abstractmethod
    def restore_cache(self, cache_key: str) -> Any | None:
        raise NotImplementedError

    @abstractmethod
    def offload_cache(self, cache_key: str, tier: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def release_cache(self, cache_key: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def get_cache_stats(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def validate_cache(self, cache_key: str, manifest: CacheManifest) -> CompatibilityVerdict:
        raise NotImplementedError

    @abstractmethod
    def synchronize(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def shutdown(self) -> None:
        raise NotImplementedError
