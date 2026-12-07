"""Capability-based runtime selection with explicit fallback reporting."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..core.config import Settings
from ..kv.adapters.base import KVCacheAdapter
from ..kv.adapters.lmcache_adapter import LMCacheAdapter
from ..kv.adapters.mock_adapter import MockKVCacheAdapter
from ..kv.adapters.transformers_adapter import TransformersAdapter
from ..kv.adapters.vllm_adapter import VLLMAdapter


@dataclass
class RuntimeSelection:
    adapter: KVCacheAdapter
    requested: str
    selected: str
    fallback: bool
    report: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "selected": self.selected,
            "fallback": self.fallback,
            "capabilities": self.adapter.get_capabilities().to_dict(),
            "report": self.report,
        }


def select_runtime(settings: Settings | None = None) -> RuntimeSelection:
    settings = settings or Settings()
    requested = settings.kv_runtime
    factories: dict[str, Any] = {
        "mock": lambda: MockKVCacheAdapter(settings),
        "transformers": lambda: TransformersAdapter(settings),
        "vllm": lambda: VLLMAdapter(settings),
        "lmcache": lambda: LMCacheAdapter(settings),
    }
    adapter = factories.get(requested, factories["mock"])()
    capabilities = adapter.get_capabilities()
    reasons: list[str] = []
    if requested != "mock" and not capabilities.in_process_reuse and not capabilities.prefix_reuse:
        reasons.append(f"{requested} backend has no usable cache reuse capability")
    if requested == "transformers" and "unavailable" in capabilities.runtime_version:
        reasons.append("transformers dependency unavailable")
    if requested in {"vllm", "lmcache"} and capabilities.runtime_version == "unavailable":
        reasons.append(f"{requested} package not installed")
    if reasons:
        adapter = MockKVCacheAdapter(settings)
        return RuntimeSelection(
            adapter=adapter, requested=requested, selected="mock", fallback=True,
            report={"reasons": reasons, "capabilities": capabilities.to_dict()},
        )
    return RuntimeSelection(
        adapter=adapter, requested=requested, selected=requested, fallback=False,
        report={"reasons": [], "capabilities": capabilities.to_dict()},
    )
