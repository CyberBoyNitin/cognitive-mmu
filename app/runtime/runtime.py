"""Unified CognitiveRuntime — stable async SDK facade (v1.0)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore
from .config import RuntimeConfig
from .exceptions import RuntimeClosed, RuntimeNotInitialized
from .models import UnifiedMemoryRecord
from .store import UnifiedMemoryStore


class MemoryFacade:
    def __init__(self, runtime: "CognitiveRuntime") -> None:
        self.runtime = runtime

    @property
    def store_api(self) -> UnifiedMemoryStore:
        self.runtime._require_ready()
        return self.runtime.unified

    async def store(
        self,
        content: str,
        namespace: str = "default",
        descriptor: str = "",
        memory_type: str = "SEMANTIC",
        agent_id: str = "",
        task_id: str = "",
        source_id: str = "",
        confidence: float = 0.0,
        **metadata: Any,
    ) -> dict[str, Any]:
        record = UnifiedMemoryRecord(
            memory_id=f"MEM_{self.runtime.store.next_sequence('unified_memory'):06d}",
            namespace_id=namespace,
            owner_id=metadata.pop("owner_id", ""),
            agent_id=agent_id,
            task_id=task_id,
            content_reference=content,
            semantic_descriptor=descriptor or content[:120],
            memory_type=memory_type,
            source_id=source_id,
            confidence=confidence,
            provenance={"sdk": "v1.0", "agent_id": agent_id},
            **({"metadata": metadata} if metadata else {}),
        )
        return self.store_api.store(record).to_dict()

    async def retrieve(
        self,
        query: str,
        namespace: str | None = None,
        top_k: int | None = None,
        policy: str | None = None,
    ) -> list[dict[str, Any]]:
        records = self.store_api.retrieve(
            query, namespace, top_k or self.runtime.config.max_retrieval_results
        )
        results = [r.to_dict() for r in records]
        if policy:
            trusted = self.runtime.system.integrity.retrieve(query, policy)
            for item in trusted:
                if not any(r["memory_id"] == item["memory_id"] for r in results):
                    results.append(item)
        return results

    async def update(self, memory_id: str, **fields: Any) -> dict[str, Any] | None:
        record = self.store_api.update(memory_id, **fields)
        return record.to_dict() if record else None

    async def forget(self, memory_id: str) -> bool:
        return self.store_api.delete(memory_id)

    async def list(self, namespace: str | None = None) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self.store_api.list(namespace)]


class CognitiveRuntime:
    """Stable entry point for applications using Cognitive MMU."""

    def __init__(
        self,
        config: RuntimeConfig | str | Path | dict[str, Any] | None = None,
        settings: Settings | None = None,
    ) -> None:
        if config is None:
            self.config = RuntimeConfig.from_settings(settings or Settings.from_env())
        elif isinstance(config, RuntimeConfig):
            self.config = config
            self.config.validate()
        elif isinstance(config, dict):
            self.config = RuntimeConfig.from_dict(config)
        else:
            self.config = RuntimeConfig.from_file(config)
        self.settings = settings or self._settings_from_config()
        self.system: Any = None
        self.store: LifecycleStore | None = None
        self.unified: UnifiedMemoryStore | None = None
        self.memory = MemoryFacade(self)
        self._ready = False
        self._closed = False

    def _settings_from_config(self) -> Settings:
        base = Settings.from_env()
        return replace(
            base,
            db_path=Path(self.config.db_path),
            documents_dir=Path(self.config.documents_dir),
            media_storage_path=Path(self.config.media_storage_path),
            trust_retrieval_policy=self.config.trust_retrieval_policy,
            prefetch_mode=self.config.prefetch_mode,
            kv_runtime=self.config.kv_runtime,
            enable_multi_agent_memory=self.config.multi_agent,
            enable_multimodal_memory=self.config.enable_multimodal,
            max_l1_tokens=self.config.max_l1_tokens,
        )

    def _require_ready(self) -> None:
        if self._closed:
            raise RuntimeClosed("runtime has been shut down")
        if not self._ready or self.unified is None or self.system is None:
            raise RuntimeNotInitialized("call await runtime.initialize() first")

    async def initialize(self) -> "CognitiveRuntime":
        if self._ready:
            return self
        from ..system import CognitiveMMUSystem

        self.settings.ensure_directories()
        self.system = CognitiveMMUSystem.create(self.settings)
        self.store = self.system.store
        self.unified = UnifiedMemoryStore(self.store)
        self._ready = True
        return self

    async def shutdown(self) -> None:
        if self._closed:
            return
        self._require_ready()
        self.system.close()
        self._closed = True
        self._ready = False

    async def verify(self, memory_id: str, verified_by: str = "system") -> dict[str, Any]:
        self._require_ready()
        row = self.store.get("integrity_memories", "memory_id", memory_id)
        record = self.unified.get(memory_id)
        if row is None and record is not None:
            self.system.integrity.register_memory(
                memory_id, record.content_reference, record.source_id,
                agent_id=record.agent_id, confidence=record.confidence,
                provenance=record.provenance,
            )
        result = self.system.integrity.verify(memory_id, verified_by)
        if record is not None and "status" in result:
            self.unified.update(memory_id, verification_status=result["status"])
        return result

    async def retrieve_trusted(
        self, query: str, policy: str | None = None, namespace: str | None = None
    ) -> list[dict[str, Any]]:
        self._require_ready()
        return [
            r for r in self.system.integrity.retrieve(
                query, policy or self.config.trust_retrieval_policy
            )
            if namespace is None or r.get("memory_id", "").startswith(namespace)
        ]

    async def predict(self, query: str) -> list[dict[str, Any]]:
        self._require_ready()
        task = self.system.manager.planner.plan(query)
        predictions = self.system.manager.predictor.predict_next_pages(task, set())
        return [p.to_dict() for p in predictions]

    async def quarantine(self, memory_id: str, reason: str) -> bool:
        self._require_ready()
        row = self.store.get("integrity_memories", "memory_id", memory_id)
        record = self.unified.get(memory_id)
        if row is None and record is not None:
            self.system.integrity.register_memory(
                memory_id, record.content_reference, record.source_id,
                agent_id=record.agent_id, confidence=record.confidence,
                provenance=record.provenance,
            )
        ok = self.system.integrity.quarantine(memory_id, reason)
        if ok:
            self.unified.update(memory_id, verification_status="QUARANTINED")
        return ok

    async def status(self) -> dict[str, Any]:
        self._require_ready()
        return {
            "version": self.config.version,
            "schema_version": self.config.schema_version,
            "ready": self._ready,
            "runtime": {
                "semantic": self.system.manager.get_memory_state(),
                "adaptive": self.system.adaptive.status(),
                "distributed": self.system.fabric.status(),
                "integrity": self.system.integrity.status(),
                "multimodal": self.system.multimodal.statistics(),
                "kv": self.system.kv.get_status(),
            },
            "unified_memories": len(self.unified.list(limit=10000)),
            "timestamp": utc_now(),
        }

    async def inspect(self, memory_id: str) -> dict[str, Any]:
        self._require_ready()
        integrity = self.system.integrity.inspector.inspect(memory_id)
        unified = self.unified.get(memory_id)
        return {
            "unified": unified.to_dict() if unified else {},
            "integrity": integrity,
            "explanation": integrity.get("explanation", "no verification history"),
        }

    async def migrate(self) -> int:
        self._require_ready()
        return self.unified.migrate_from_v09()

    @property
    def execution(self) -> Any:
        self._require_ready()
        return self.system.kv

    @property
    def distributed(self) -> Any:
        self._require_ready()
        return self.system.fabric

    @property
    def adaptive(self) -> Any:
        self._require_ready()
        return self.system.adaptive

    @property
    def multimodal(self) -> Any:
        self._require_ready()
        return self.system.multimodal

    @property
    def verification(self) -> Any:
        self._require_ready()
        return self.system.integrity

    @property
    def governance(self) -> Any:
        self._require_ready()
        return self.system.cognitive

    async def __aenter__(self) -> "CognitiveRuntime":
        return await self.initialize()

    async def __aexit__(self, *exc: Any) -> None:
        await self.shutdown()
