"""Application composition root."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .adaptive.controller import AdaptiveMemoryController
from .cognitive.controller import CognitiveMemoryController
from .distributed.controller import DistributedMemoryFabric
from .integrity.controller import MemoryIntegrityController
from .core.config import Settings
from .core.tokenizer import Tokenizer
from .inference.attention_observer import AttentionObserver, HuggingFaceAttentionAdapter
from .inference.cache_aware_runner import CacheAwareRunner
from .inference.inference_loop import InferenceLoop
from .inference.mock_model import MockModel
from .inference.model_interface import ChatModel
from .inference.openai_compatible import OpenAICompatibleModel
from .kv.cache_manager import KVCacheManager
from .memory.memory_manager import SemanticMemoryManager
from .memory_lifecycle.store import LifecycleStore
from .multimodal.controller import MultimodalController
from .memory.page_table import SemanticPageTable

_ACTIVE_RE = re.compile(
    r"=== ACTIVE MEMORY PAGE (\S+) \([^)]*\) ===\n(.*?)=== END \1 ===", re.S
)
_GOAL_RE = re.compile(r"CURRENT USER GOAL:\s*(.*)", re.S)


class OfflineMockAgent:
    """Honest deterministic stand-in for a real model.

    It uses descriptor search to decide which page to fetch, then quotes from
    the pages that were actually loaded. It is not a reasoning model.
    """

    def __init__(self, page_table: SemanticPageTable) -> None:
        self.page_table = page_table
        self.requested: set[str] = set()

    def responder(self, messages: list[dict[str, str]]) -> str:
        system_text = messages[0]["content"] if messages else ""
        active = list(_ACTIVE_RE.finditer(system_text))
        if active:
            evidence: list[str] = []
            for match in active:
                lines = [
                    line.strip()
                    for line in match.group(2).splitlines()
                    if line.strip()
                    and not line.strip().startswith("#")
                    and "UNTRUSTED RETRIEVED DATA" not in line
                    and not line.strip().startswith("===")
                ]
                if lines:
                    evidence.append(f"{match.group(1)}: {lines[0]}")
            return (
                "Offline MockModel (deterministic; no LLM configured). "
                "Answer grounded in active pages:\n" + "\n".join(evidence)
            )
        goal = ""
        for message in reversed(messages):
            match = _GOAL_RE.match(message.get("content", ""))
            if match:
                goal = match.group(1).strip()
                break
        for entry, _ in self.page_table.search_descriptors(goal, top_k=3):
            if entry.page_id not in self.requested:
                self.requested.add(entry.page_id)
                return f"[[FETCH_PAGE:{entry.page_id}]]"
        return (
            "Offline MockModel: no matching semantic page descriptor was found "
            "for this goal. Configure MODEL_NAME and MODEL_BASE_URL for real inference."
        )


@dataclass
class CognitiveMMUSystem:
    settings: Settings
    tokenizer: Tokenizer
    store: LifecycleStore
    manager: SemanticMemoryManager
    cognitive: CognitiveMemoryController
    multimodal: MultimodalController
    adaptive: AdaptiveMemoryController
    fabric: DistributedMemoryFabric
    integrity: MemoryIntegrityController
    model: ChatModel
    inference: InferenceLoop
    attention: AttentionObserver
    kv: KVCacheManager | None
    cache_runner: CacheAwareRunner | None

    @classmethod
    def create(
        cls,
        settings: Settings | None = None,
        model: ChatModel | None = None,
    ) -> "CognitiveMMUSystem":
        settings = settings or Settings.from_env()
        settings.ensure_directories()
        tokenizer = Tokenizer(settings.tokenizer_backend, settings.tokenizer_model)
        store = LifecycleStore(settings.db_path)
        manager = SemanticMemoryManager(settings=settings, store=store, tokenizer=tokenizer)
        if model is None:
            if settings.model_name.lower() in {"mock", ""}:
                model = MockModel(responder=OfflineMockAgent(manager.page_table).responder)
            else:
                model = OpenAICompatibleModel(
                    base_url=settings.model_base_url,
                    api_key=settings.model_api_key,
                    model=settings.model_name,
                    timeout_seconds=settings.model_timeout_seconds,
                )
        adapter = (
            HuggingFaceAttentionAdapter(settings)
            if settings.enable_attention_observer else None
        )
        attention = AttentionObserver(settings, adapter=adapter)
        manager.attention_observer = attention
        kv = KVCacheManager(store, settings) if settings.kv_cache_enabled else None
        cache_runner = (
            CacheAwareRunner(kv, tokenizer, settings) if kv is not None else None
        )
        cognitive = CognitiveMemoryController(
            store, settings, semantic_manager=manager, kv_manager=kv
        )
        multimodal = MultimodalController(
            store, settings, cognitive=cognitive, tokenizer=tokenizer
        )
        inference = InferenceLoop(
            manager, model, settings,
            attention_observer=attention if settings.enable_attention_observer else None,
            cache_runner=cache_runner,
            cognitive_controller=cognitive,
        )
        return cls(
            settings=settings,
            tokenizer=tokenizer,
            store=store,
            manager=manager,
            cognitive=cognitive,
            multimodal=multimodal,
            adaptive=AdaptiveMemoryController(
                store, settings, semantic_manager=manager, cognitive=cognitive,
                kv=kv, multimodal=multimodal,
            ),
            fabric=DistributedMemoryFabric(store, settings),
            integrity=MemoryIntegrityController(store, settings),
            model=model,
            inference=inference,
            attention=attention,
            kv=kv,
            cache_runner=cache_runner,
        )

    def close(self) -> None:
        import asyncio

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self.manager.prefetcher.close())
        if self.kv is not None:
            self.kv.shutdown()
        self.store.close()
