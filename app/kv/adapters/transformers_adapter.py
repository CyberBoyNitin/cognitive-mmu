"""Experimental HuggingFace Transformers adapter using supported cache APIs.

Only in-process cache reuse is claimed. This adapter deliberately does not
serialize raw tensors to disk or reattach caches across model versions.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import time
from dataclasses import dataclass
from typing import Any

from ...core.config import Settings
from ...core.exceptions import BackendUnsupported
from ..cache_key import CacheKeyBuilder
from ..cache_manifest import CacheManifest
from ..cache_types import CacheCapabilities, CompatibilityVerdict
from ..compatibility_validator import CompatibilityValidator
from .base import KVCacheAdapter


@dataclass
class TransformersCacheState:
    cache: Any
    token_count: int
    position_end: int
    logits_shape: tuple[int, ...]
    offloaded: bool = False
    offload_latency_ms: float = 0.0


class TransformersAdapter(KVCacheAdapter):
    name = "transformers"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.model_id = self.settings.transformers_model
        self.validator = CompatibilityValidator(self.settings)
        self._model: Any = None
        self._tokenizer: Any = None
        self._transformers: Any = None
        self._torch: Any = None
        self._error: str | None = None
        self._weight_fingerprint: str | None = None
        self._objects: dict[str, TransformersCacheState] = {}
        self.stats: dict[str, int] = {
            "prefill": 0, "reused": 0, "released": 0, "offloaded": 0, "restored": 0,
        }

    def _dependencies(self) -> tuple[Any, Any]:
        if self._model is not None:
            return self._transformers, self._torch
        if self._error:
            raise BackendUnsupported(self._error)
        try:
            import torch  # type: ignore
            import transformers  # type: ignore
        except ImportError as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            raise BackendUnsupported(self._error) from exc
        self._torch = torch
        self._transformers = transformers
        return transformers, torch

    def _load(self) -> None:
        transformers, torch = self._dependencies()
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_id)
        self._model.eval()
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        # Device is CPU by design: no GPU is required or assumed.
        self._model.to("cpu")

    def _get_cache_class(self) -> Any:
        transformers, _ = self._dependencies()
        return transformers.cache_utils.DynamicCache

    def get_capabilities(self) -> CacheCapabilities:
        try:
            transformers, torch = self._dependencies()
            version = transformers.__version__
            notes = [
                "In-process DynamicCache reuse only; cache export/import is not claimed.",
                f"Model: {self.model_id}",
                "CPU execution; no GPU memory statistics are synthesized.",
                "CPU offload uses DynamicCache.offload(); prefetch() requires a CUDA stream.",
            ]
            return CacheCapabilities(
                runtime="transformers",
                runtime_version=version,
                gpu_cache_access=bool(torch.cuda.is_available()),
                cpu_offloading=hasattr(self._get_cache_class(), "offload"),
                nvme_offloading=False,
                prefix_reuse=True,
                arbitrary_block_relocation=False,
                attention_inspection=False,
                cache_export="unsupported",
                cache_import="unsupported",
                in_process_reuse=True,
                notes=notes,
            )
        except BackendUnsupported as exc:
            return CacheCapabilities(
                runtime="transformers", runtime_version="unavailable",
                notes=[str(exc), "Fallback to mock adapter is required."],
            )

    def get_runtime_metadata(self) -> dict[str, Any]:
        transformers, torch = self._dependencies()
        self._load()
        config = self._model.config
        return {
            "runtime": "transformers",
            "version": transformers.__version__,
            "torch_version": torch.__version__,
            "device": "cpu",
            "cuda_available": bool(torch.cuda.is_available()),
            "model_id": self.model_id,
            "model_class": type(self._model).__name__,
            "tokenizer_class": type(self._tokenizer).__name__,
            "vocab_size": int(getattr(config, "vocab_size", 0)),
            "forward_supports_cache": "cache" in inspect.signature(self._model.forward).parameters,
        }

    def _weight_fingerprint_value(self) -> str:
        if self._weight_fingerprint is not None:
            return self._weight_fingerprint
        self._load()
        digest = hashlib.sha256()
        for name, tensor in sorted(self._model.state_dict().items()):
            digest.update(name.encode("utf-8"))
            digest.update(str(tuple(tensor.shape)).encode("utf-8"))
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        self._weight_fingerprint = digest.hexdigest()
        return self._weight_fingerprint

    def build_manifest(
        self,
        token_ids: list[int],
        position_ids: list[int] | None = None,
        prompt_fingerprint: str = "",
        token_fingerprint: str = "",
        prefix_fingerprint: str = "",
        session_id: str = "",
        tenant_id: str = "default",
    ) -> CacheManifest:
        _, torch = self._dependencies()
        self._load()
        config = self._model.config
        positions = position_ids or list(range(len(token_ids)))
        vocab = self._tokenizer.get_vocab()
        vocab_fp = hashlib.sha256(
            json.dumps(vocab, sort_keys=True).encode("utf-8")
        ).hexdigest()
        max_pos = int(
            getattr(config, "max_position_embeddings", 0)
            or getattr(config, "n_positions", 0)
            or 0
        )
        return CacheManifest(
            architecture=type(self._model).__name__,
            model_id=self.model_id,
            model_revision="local_cache",
            weight_fingerprint=self._weight_fingerprint_value(),
            tokenizer_id=getattr(self._tokenizer, "name_or_path", self.model_id),
            tokenizer_revision="local_cache",
            vocab_fingerprint=vocab_fp,
            layer_count=int(getattr(config, "n_layer", getattr(config, "num_hidden_layers", 0))),
            attention_heads=int(getattr(config, "n_head", getattr(config, "num_attention_heads", 0))),
            kv_heads=int(getattr(config, "n_head", getattr(config, "num_attention_heads", 0))),
            head_dim=int(getattr(config, "head_dim", max(1, getattr(config, "n_embd", 1)) // max(1, getattr(config, "n_head", 1)))),
            dtype=str(self._model.dtype).replace("torch.", ""),
            layout="transformers_dynamic_cache_v1",
            rope_theta=float(getattr(config, "rope_theta", 0) or 0),
            rope_scaling="none" if not getattr(config, "rope_scaling", None) else "configured",
            max_position_embeddings=max_pos,
            sliding_window=getattr(config, "sliding_window", None),
            attention_impl=str(getattr(config, "attn_implementation", "default")),
            quantization="none",
            adapter_id="none",
            position_start=positions[0] if positions else 0,
            position_end=positions[-1] if positions else 0,
            position_ids_fingerprint=CacheKeyBuilder.position_fingerprint(positions),
            runtime_name="transformers",
            runtime_version=self._transformers.__version__,
            tensor_parallel=1,
            pipeline_parallel=1,
            block_size=1,
            namespace=self.settings.kv_cache_namespace,
            session_id=session_id,
            tenant_id=tenant_id,
            prompt_fingerprint=prompt_fingerprint,
            token_fingerprint=token_fingerprint,
            prefix_fingerprint=prefix_fingerprint,
        )

    def _new_cache(self) -> Any:
        transformers, _ = self._dependencies()
        return transformers.cache_utils.DynamicCache()

    def _forward(
        self, token_ids: list[int], position_ids: list[int], cache_state: Any
    ) -> Any:
        _, torch = self._dependencies()
        input_ids = torch.tensor([token_ids], dtype=torch.long)
        positions = torch.tensor([position_ids], dtype=torch.long)
        params = inspect.signature(self._model.forward).parameters
        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "position_ids": positions,
            "use_cache": True,
        }
        if "cache" in params:
            kwargs["cache"] = cache_state
        else:
            kwargs["past_key_values"] = cache_state
        with torch.no_grad():
            return self._model(**kwargs)

    def prefill(
        self,
        token_ids: list[int],
        manifest: CacheManifest,
        cache_key: str,
        position_ids: list[int] | None = None,
        cached_state: Any = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        self._load()
        positions = position_ids or list(range(len(token_ids)))
        state = cached_state.cache if isinstance(cached_state, TransformersCacheState) else self._new_cache()
        output = self._forward(token_ids, positions, state)
        cache_obj = getattr(output, "cache", None)
        if cache_obj is None:
            cache_obj = getattr(output, "past_key_values", state)
        result = TransformersCacheState(
            cache=cache_obj,
            token_count=len(token_ids),
            position_end=positions[-1] if positions else 0,
            logits_shape=tuple(output.logits.shape),
        )
        self._objects[cache_key] = result
        self.stats["prefill"] += int(cached_state is None)
        self.stats["reused"] += int(cached_state is not None)
        return {
            "status": "reused_in_process" if cached_state is not None else "prefilled",
            "prefill_tokens": 0 if cached_state is not None else len(token_ids),
            "cache_key": cache_key,
            "position_end": result.position_end,
            "logits_shape": list(result.logits_shape),
            "latency_ms": (time.perf_counter() - started) * 1000.0,
            "simulated_byte_size": sum(
                t.numel() * t.element_size()
                for layer in getattr(cache_obj, "layers", [])
                for t in (layer.keys, layer.values)
            ) or len(token_ids) * 8,
        }

    def lookup_prefix(self, cache_key: str) -> TransformersCacheState | None:
        return self._objects.get(cache_key)

    def restore_cache(self, cache_key: str) -> TransformersCacheState | None:
        """In-process restore using documented DynamicCache.prefetch() when supported."""
        state = self._objects.get(cache_key)
        if state is None:
            return None
        if state.offloaded:
            started = time.perf_counter()
            cache = state.cache
            if hasattr(cache, "prefetch_stream"):
                for index in range(len(getattr(cache, "layers", []))):
                    cache.prefetch(index)
            # On CPU-only hosts tensors are already addressable; no fabricated
            # GPU stream transfer is claimed.
            state.offloaded = False
            self.stats["restored"] += 1
            state.offload_latency_ms = (time.perf_counter() - started) * 1000.0
        return state

    def continue_from(
        self, cache_key: str, next_token_ids: list[int]
    ) -> dict[str, Any]:
        """Verify a cache hit by continuing from the existing state."""
        state = self.restore_cache(cache_key)
        if state is None:
            raise BackendUnsupported("no in-process cache for this key")
        positions = list(range(state.position_end + 1, state.position_end + 1 + len(next_token_ids)))
        started = time.perf_counter()
        output = self._forward(next_token_ids, positions, state.cache)
        return {
            "status": "continued_from_cache",
            "prefill_tokens_avoided": state.token_count,
            "new_tokens": len(next_token_ids),
            "position_range": [positions[0], positions[-1]],
            "logits_shape": list(tuple(output.logits.shape)),
            "latency_ms": (time.perf_counter() - started) * 1000.0,
        }

    def offload_cache(self, cache_key: str, tier: str) -> bool:
        """Offload through the documented DynamicCache.offload(layer_idx) API."""
        state = self._objects.get(cache_key)
        if state is None:
            return False
        if tier not in {"L2_CPU", "cpu", "CPU"}:
            return False
        started = time.perf_counter()
        cache = state.cache
        for index in range(len(getattr(cache, "layers", []))):
            cache.offload(index)
        state.offloaded = True
        state.offload_latency_ms = (time.perf_counter() - started) * 1000.0
        self.stats["offloaded"] += 1
        return True

    def release_cache(self, cache_key: str) -> bool:
        removed = self._objects.pop(cache_key, None) is not None
        self.stats["released"] += int(removed)
        return removed

    def get_cache_stats(self) -> dict[str, Any]:
        return {**self.stats, "in_process_objects": len(self._objects)}

    def validate_cache(self, cache_key: str, manifest: CacheManifest) -> CompatibilityVerdict:
        active = self.build_manifest(
            token_ids=[0] * max(1, manifest.position_end - manifest.position_start + 1),
            position_ids=list(range(manifest.position_start, manifest.position_end + 1)),
            prompt_fingerprint=manifest.prompt_fingerprint,
            token_fingerprint=manifest.token_fingerprint,
            prefix_fingerprint=manifest.prefix_fingerprint,
            session_id=manifest.session_id,
            tenant_id=manifest.tenant_id,
        )
        return self.validator.validate(manifest, active, namespace=manifest.namespace)

    def synchronize(self) -> None:
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.synchronize()

    def shutdown(self) -> None:
        self._objects.clear()
        self._model = None
        self._tokenizer = None
