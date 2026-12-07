"""Exact prompt materialization and supported cache reuse at safe boundaries."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from ..core.config import Settings
from ..core.tokenizer import Tokenizer
from ..kv.cache_key import CacheKeyBuilder, canonical_json, sha256_text
from ..kv.cache_manifest import CacheManifest
from ..kv.cache_manager import CacheLookupResult, KVCacheManager
from ..kv.cache_types import StorageTier


@dataclass
class ExecutionResult:
    cache_hit: bool
    cache_address: str
    cache_key: str
    prefill_tokens: int
    prefill_tokens_avoided: int
    prefill_latency_ms: float
    lookup_latency_ms: float
    reason: str
    status: str
    byte_size: int = 0
    verification: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cache_hit": self.cache_hit,
            "cache_address": self.cache_address,
            "cache_key": self.cache_key,
            "prefill_tokens": self.prefill_tokens,
            "prefill_tokens_avoided": self.prefill_tokens_avoided,
            "prefill_latency_ms": round(self.prefill_latency_ms, 3),
            "lookup_latency_ms": round(self.lookup_latency_ms, 3),
            "reason": self.reason,
            "status": self.status,
            "byte_size": self.byte_size,
            "verification": self.verification,
        }


class CacheAwareRunner:
    """Materializes exact contexts; never concatenates context-free page KV."""

    def __init__(
        self,
        kv_manager: KVCacheManager,
        tokenizer: Tokenizer,
        settings: Settings | None = None,
    ) -> None:
        self.kv = kv_manager
        self.tokenizer = tokenizer
        self.settings = settings or kv_manager.settings

    def _prompt_fingerprint(self, messages: list[dict[str, str]]) -> str:
        return sha256_text(
            canonical_json({"messages": messages, "template_version": "v3_context"})
        )

    def build_manifest(
        self,
        token_ids: list[int],
        position_ids: list[int],
        prompt_fingerprint: str,
        session_id: str,
        tenant_id: str,
    ) -> CacheManifest:
        token_fp = CacheKeyBuilder.token_fingerprint(token_ids)
        prefix_fp = CacheKeyBuilder.prefix_fingerprint(token_ids[:-1], token_ids[-1:])
        adapter = self.kv.adapter
        if hasattr(adapter, "build_manifest"):
            try:
                return adapter.build_manifest(
                    token_ids=token_ids,
                    position_ids=position_ids,
                    prompt_fingerprint=prompt_fingerprint,
                    token_fingerprint=token_fp,
                    prefix_fingerprint=prefix_fp,
                    session_id=session_id,
                    tenant_id=tenant_id,
                )
            except Exception:
                pass  # adapter unavailable: use generic manifest, cache lookups will miss
        runtime = adapter.get_runtime_metadata()
        return CacheManifest(
            architecture=runtime.get("model_class", "mock_runtime"),
            model_id=runtime.get("model_id", "mock"),
            model_revision=runtime.get("version", "0.3"),
            weight_fingerprint=sha256_text(canonical_json(runtime)),
            tokenizer_id=self.tokenizer.model,
            tokenizer_revision=self.tokenizer.backend,
            vocab_fingerprint=token_fp,
            layer_count=0, attention_heads=0, kv_heads=0, head_dim=0,
            dtype="simulated", layout="mock_cache_v1",
            rope_theta=0.0, rope_scaling="none",
            max_position_embeddings=self.settings.max_l1_tokens,
            sliding_window=None, attention_impl="mock",
            quantization="none", adapter_id="none",
            position_start=position_ids[0] if position_ids else 0,
            position_end=position_ids[-1] if position_ids else 0,
            position_ids_fingerprint=CacheKeyBuilder.position_fingerprint(position_ids),
            runtime_name=runtime.get("runtime", "mock"),
            runtime_version=runtime.get("version", "0.3"),
            namespace=self.settings.kv_cache_namespace,
            session_id=session_id, tenant_id=tenant_id,
            prompt_fingerprint=prompt_fingerprint,
            token_fingerprint=token_fp, prefix_fingerprint=prefix_fp,
        )

    async def prepare(
        self,
        messages: list[dict[str, str]],
        semantic_page_ids: list[str],
        session_id: str,
        task_id: str,
        next_token_ids: list[int] | None = None,
    ) -> ExecutionResult:
        """Resolve reusable execution state before a model call."""
        started = time.perf_counter()
        self.kv.begin_task(session_id, task_id)
        prompt_text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        token_ids = self.tokenizer.encode(prompt_text)
        position_ids = list(range(len(token_ids)))
        prompt_fp = self._prompt_fingerprint(messages)
        manifest = self.build_manifest(
            token_ids, position_ids, prompt_fp, session_id, "default"
        )
        cache_key = CacheKeyBuilder.build(
            token_ids=token_ids,
            prefix_ids=token_ids[:-1],
            position_ids=position_ids,
            manifest_fingerprint=manifest.fingerprint(),
            namespace=self.settings.kv_cache_namespace,
            tenant=manifest.tenant_id,
            session=session_id,
            application="cmmu",
            isolation=self.settings.kv_cache_namespace,
            prompt_template_version=manifest.prompt_template_version,
        )
        lookup: CacheLookupResult = self.kv.lookup(cache_key, manifest, session_id)
        if lookup.found and lookup.handle is not None:
            verification = None
            adapter = self.kv.adapter
            if hasattr(adapter, "continue_from") and next_token_ids:
                try:
                    verification = adapter.continue_from(cache_key, next_token_ids)
                except Exception as exc:
                    verification = {"status": "continuation_unavailable", "error": str(exc)}
            return ExecutionResult(
                cache_hit=True,
                cache_address=lookup.cache_address,
                cache_key=cache_key,
                prefill_tokens=0,
                prefill_tokens_avoided=len(token_ids),
                prefill_latency_ms=0.0,
                lookup_latency_ms=lookup.latency_ms,
                reason=lookup.reason,
                status="cache_hit",
                byte_size=lookup.handle.byte_size,
                verification=verification,
            )

        prefill_started = time.perf_counter()
        prefill = self.kv.adapter.prefill(
            token_ids, manifest, cache_key, position_ids=position_ids
        )
        prefill_ms = (time.perf_counter() - prefill_started) * 1000.0
        byte_size = int(
            prefill.get("byte_size", prefill.get("simulated_byte_size", len(token_ids)))
        )
        handle = self.kv.register_cache_object(
            manifest=manifest,
            cache_key=cache_key,
            byte_size=byte_size,
            token_ids=token_ids,
            semantic_page_ids=semantic_page_ids,
        )
        # Only adapters with a supported payload export can populate the
        # simulated GPU tier. Transformers in-process cache stays in-process.
        payload = None
        if hasattr(self.kv.adapter, "lookup_prefix"):
            try:
                payload = self.kv.adapter.lookup_prefix(cache_key)
            except Exception:
                payload = None
        if isinstance(payload, (bytes, bytearray)):
            payload = bytes(payload)
            self.kv.storages[StorageTier.GPU].put(
                str(handle.cache_address), payload, manifest
            )
            handle.integrity_checksum = self.kv.integrity.checksum(payload)
            self.kv.registry.update_handle(handle, manifest)
        else:
            handle.metadata["execution_payload"] = "in_process_only"
        self.kv.register_materialization(
            materialization_id=f"MAT_{task_id}_{int(started * 1000)}",
            cache_address=str(handle.cache_address),
            prompt_fingerprint=prompt_fp,
            page_ids=semantic_page_ids,
            task_id=task_id,
            metadata={"cache_key": cache_key, "token_count": len(token_ids)},
        )
        return ExecutionResult(
            cache_hit=False,
            cache_address=str(handle.cache_address),
            cache_key=cache_key,
            prefill_tokens=len(token_ids),
            prefill_tokens_avoided=0,
            prefill_latency_ms=prefill_ms,
            lookup_latency_ms=lookup.latency_ms,
            reason=prefill.get("status", "prefilled"),
            status="prefill_computed",
            byte_size=byte_size,
        )
