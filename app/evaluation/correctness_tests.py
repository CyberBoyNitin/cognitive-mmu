"""Reusable correctness probes for execution-memory safety."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

from ..core.config import Settings
from ..core.exceptions import CacheIntegrityError
from ..kv.cache_integrity import CacheIntegrity
from ..kv.cache_manifest import CacheManifest
from ..kv.cache_types import CompatibilityResult
from ..kv.compatibility_validator import CompatibilityValidator


def base_manifest(**overrides: Any) -> CacheManifest:
    values = {
        "architecture": "TestModel", "model_id": "test/model", "model_revision": "r1",
        "weight_fingerprint": "weights1", "tokenizer_id": "test/tokenizer",
        "tokenizer_revision": "r1", "vocab_fingerprint": "vocab1",
        "layer_count": 4, "attention_heads": 4, "kv_heads": 4, "head_dim": 8,
        "dtype": "float32", "layout": "test_layout_v1", "rope_theta": 10000.0,
        "rope_scaling": "none", "max_position_embeddings": 1024,
        "sliding_window": None, "attention_impl": "sdpa", "quantization": "none",
        "adapter_id": "none", "position_start": 0, "position_end": 15,
        "position_ids_fingerprint": "pos1", "cache_format_version": 1,
        "runtime_name": "mock", "runtime_version": "0.3", "namespace": "default",
        "session_id": "session1", "tenant_id": "default",
        "token_fingerprint": "tok1", "prefix_fingerprint": "pfx1",
        "prompt_fingerprint": "prompt1",
    }
    values.update(overrides)
    return CacheManifest(**values)


def check_compatibility_matrix(settings: Settings | None = None) -> dict[str, Any]:
    validator = CompatibilityValidator(settings)
    active = base_manifest()
    cases = {
        "exact": active,
        "model": replace(active, model_id="other/model"),
        "tokenizer": replace(active, tokenizer_id="other/tokenizer"),
        "rope": replace(active, rope_theta=5000.0),
        "position": replace(active, position_start=4, position_end=19),
        "dtype": replace(active, dtype="float16"),
        "layout": replace(active, layout="other_layout"),
        "adapter": replace(active, adapter_id="lora_x"),
        "version": replace(active, cache_format_version=2),
        "token": replace(active, token_fingerprint="tok2"),
    }
    results = {
        name: validator.validate(cached, active).result.value
        for name, cached in cases.items()
    }
    return {
        "results": results,
        "exact_is_reusable": results["exact"] == CompatibilityResult.EXACT_MATCH.value,
        "all_mismatches_rejected": all(
            value != CompatibilityResult.EXACT_MATCH.value
            for name, value in results.items() if name != "exact"
        ),
    }


def check_integrity_roundtrip(settings: Settings | None = None) -> dict[str, Any]:
    integrity = CacheIntegrity(enabled=True)
    manifest = base_manifest()
    payload = b"cmmu-kv-test-payload" * 8
    envelope = integrity.wrap(manifest, payload)
    recovered_manifest, recovered_payload = integrity.unwrap(envelope)
    corrupted = bytearray(envelope)
    corrupted[-3] ^= 0xFF
    rejected = False
    try:
        integrity.unwrap(bytes(corrupted))
    except CacheIntegrityError:
        rejected = True
    return {
        "manifest_roundtrip": recovered_manifest.fingerprint() == manifest.fingerprint(),
        "payload_roundtrip": recovered_payload == payload,
        "corruption_rejected": rejected,
    }
