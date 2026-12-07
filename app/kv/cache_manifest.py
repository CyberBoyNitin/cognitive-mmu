"""Strict, versioned compatibility manifest for every KV cache object."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from .cache_types import CompatibilityResult


@dataclass
class CacheManifest:
    """Describes the exact execution configuration that produced a cache.

    Shape alone never proves compatibility; every field below participates in
    the compatibility decision unless explicitly marked as informational.
    """

    architecture: str
    model_id: str
    model_revision: str = "unknown"
    weight_fingerprint: str = "unknown"
    tokenizer_id: str = "unknown"
    tokenizer_revision: str = "unknown"
    vocab_fingerprint: str = "unknown"
    layer_count: int = 0
    attention_heads: int = 0
    kv_heads: int = 0
    head_dim: int = 0
    dtype: str = "unknown"
    layout: str = "unknown"
    rope_theta: float | None = None
    rope_scaling: str = "none"
    max_position_embeddings: int = 0
    sliding_window: int | None = None
    attention_impl: str = "unknown"
    quantization: str = "none"
    adapter_id: str = "none"
    position_start: int = 0
    position_end: int = 0
    position_ids_fingerprint: str = ""
    cache_format_version: int = 1
    runtime_name: str = "unknown"
    runtime_version: str = "unknown"
    tensor_parallel: int = 1
    pipeline_parallel: int = 1
    block_size: int = 0
    namespace: str = "default"
    session_id: str = ""
    tenant_id: str = "default"
    prompt_fingerprint: str = ""
    token_fingerprint: str = ""
    prefix_fingerprint: str = ""
    prompt_template_version: str = "v1"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self), sort_keys=True))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CacheManifest":
        known = {key: data[key] for key in cls.__dataclass_fields__ if key in data}
        return cls(**known)

    def fingerprint(self) -> str:
        import hashlib

        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def check_against(
        self, other: "CacheManifest", *, require_exact: bool = True,
        allow_cross_session: bool = False, namespace: str | None = None,
    ) -> tuple[CompatibilityResult, list[str]]:
        """Compare against the active runtime manifest. Never shape-only."""
        reasons: list[str] = []
        strict_pairs = {
            "architecture": CompatibilityResult.MODEL_INCOMPATIBLE,
            "model_id": CompatibilityResult.MODEL_INCOMPATIBLE,
            "model_revision": CompatibilityResult.MODEL_INCOMPATIBLE,
            "weight_fingerprint": CompatibilityResult.MODEL_INCOMPATIBLE,
            "tokenizer_id": CompatibilityResult.TOKENIZER_INCOMPATIBLE,
            "tokenizer_revision": CompatibilityResult.TOKENIZER_INCOMPATIBLE,
            "vocab_fingerprint": CompatibilityResult.TOKENIZER_INCOMPATIBLE,
            "dtype": CompatibilityResult.DTYPE_INCOMPATIBLE,
            "layout": CompatibilityResult.LAYOUT_INCOMPATIBLE,
            "attention_impl": CompatibilityResult.BACKEND_UNSUPPORTED,
            "quantization": CompatibilityResult.MODEL_INCOMPATIBLE,
            "adapter_id": CompatibilityResult.ADAPTER_INCOMPATIBLE,
            "runtime_name": CompatibilityResult.BACKEND_UNSUPPORTED,
        }
        for key, result in strict_pairs.items():
            if getattr(self, key) != getattr(other, key):
                return result, [f"{key}: {getattr(self, key)} != {getattr(other, key)}"]
        numeric_pairs = {
            "layer_count", "attention_heads", "kv_heads", "head_dim",
            "max_position_embeddings", "rope_theta", "sliding_window",
            "tensor_parallel", "pipeline_parallel", "block_size",
        }
        for key in sorted(numeric_pairs):
            if getattr(self, key) != getattr(other, key):
                return CompatibilityResult.MODEL_INCOMPATIBLE, [
                    f"{key}: {getattr(self, key)} != {getattr(other, key)}"
                ]
        for key in ("rope_scaling", "prompt_template_version"):
            if getattr(self, key) != getattr(other, key):
                return CompatibilityResult.POSITION_INCOMPATIBLE, [
                    f"{key}: {getattr(self, key)} != {getattr(other, key)}"
                ]
        if self.cache_format_version != other.cache_format_version:
            return CompatibilityResult.VERSION_INCOMPATIBLE, ["cache_format_version mismatch"]
        if self.runtime_version != other.runtime_version:
            return CompatibilityResult.BACKEND_UNSUPPORTED, ["runtime_version mismatch"]
        if self.token_fingerprint != other.token_fingerprint:
            return CompatibilityResult.TOKENIZER_INCOMPATIBLE, ["token fingerprint mismatch"]
        if self.prefix_fingerprint != other.prefix_fingerprint:
            return CompatibilityResult.POSITION_INCOMPATIBLE, ["prefix history mismatch"]
        if self.position_start != other.position_start or self.position_end != other.position_end:
            return CompatibilityResult.POSITION_INCOMPATIBLE, [
                f"position range {self.position_start}-{self.position_end} != "
                f"{other.position_start}-{other.position_end}"
            ]
        if self.position_ids_fingerprint != other.position_ids_fingerprint:
            return CompatibilityResult.POSITION_INCOMPATIBLE, ["position ids mismatch"]
        effective_namespace = namespace or other.namespace
        if self.namespace != effective_namespace or self.tenant_id != other.tenant_id:
            return CompatibilityResult.NAMESPACE_DENIED, ["namespace or tenant mismatch"]
        if not allow_cross_session and self.session_id and self.session_id != other.session_id:
            return CompatibilityResult.NAMESPACE_DENIED, ["cross-session reuse disabled"]
        if require_exact and self.prompt_fingerprint != other.prompt_fingerprint:
            return CompatibilityResult.MODEL_INCOMPATIBLE, ["prompt fingerprint mismatch"]
        if reasons:
            return CompatibilityResult.BACKEND_UNSUPPORTED, reasons
        return CompatibilityResult.EXACT_MATCH, ["all compatibility fields matched"]
