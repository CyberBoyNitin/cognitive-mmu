from __future__ import annotations

import pytest

from app.core.config import Settings
from app.core.exceptions import CacheIntegrityError
from app.evaluation.correctness_tests import (
    base_manifest,
    check_compatibility_matrix,
    check_integrity_roundtrip,
)
from app.kv.cache_handle import KVCacheAddress
from app.kv.cache_integrity import CacheIntegrity
from app.kv.cache_key import CacheKeyBuilder
from app.kv.cache_manifest import CacheManifest
from app.kv.cache_types import CompatibilityResult
from app.kv.compatibility_validator import CompatibilityValidator
from app.memory.page_store import PageStore


def test_virtual_address_allocation_and_parsing(tmp_path) -> None:
    store = PageStore(tmp_path / "cache.db")
    try:
        first = KVCacheAddress.from_sequence(1)
        second = KVCacheAddress.from_sequence(2)
        assert str(first) == "CMMU_KV_000001"
        assert str(second) == "CMMU_KV_000002"
        assert KVCacheAddress.parse(str(first)) == first
        with pytest.raises(ValueError):
            KVCacheAddress.parse("PAGE_000001")
    finally:
        store.close()


def test_manifest_compatibility_matrix() -> None:
    result = check_compatibility_matrix()
    assert result["exact_is_reusable"]
    assert result["all_mismatches_rejected"]
    assert result["results"]["position"] == CompatibilityResult.POSITION_INCOMPATIBLE.value


def test_cache_key_is_deterministic_and_prefix_sensitive() -> None:
    kwargs = {
        "token_ids": [1, 2, 3], "prefix_ids": [1, 2], "position_ids": [0, 1, 2],
        "manifest_fingerprint": "fp", "namespace": "default", "tenant": "t", "session": "s",
    }
    first = CacheKeyBuilder.build(**kwargs)
    assert first == CacheKeyBuilder.build(**kwargs)
    assert first != CacheKeyBuilder.build(**{**kwargs, "token_ids": [1, 2, 4]})
    assert CacheKeyBuilder.prefix_fingerprint([1, 2], [3]) != CacheKeyBuilder.prefix_fingerprint([9, 2], [3])


def test_integrity_roundtrip_and_corruption() -> None:
    result = check_integrity_roundtrip()
    assert all(result.values())
    integrity = CacheIntegrity(enabled=True)
    manifest = base_manifest()
    envelope = integrity.wrap(manifest, b"payload")
    with pytest.raises(CacheIntegrityError):
        integrity.unwrap(envelope + b"junk")
    assert integrity.checksum(b"a") != integrity.checksum(b"b")


def test_atomic_file_write_and_manifest_version(tmp_path) -> None:
    integrity = CacheIntegrity(enabled=True)
    path = tmp_path / "nested" / "cache.kvcache"
    integrity.write_atomic(path, b"data")
    assert path.read_bytes() == b"data"
    manifest = base_manifest(cache_format_version=2)
    envelope = integrity.wrap(manifest, b"data")
    with pytest.raises(CacheIntegrityError):
        integrity.unwrap(envelope)


def test_cross_session_and_namespace_denied() -> None:
    validator = CompatibilityValidator(Settings())
    active = base_manifest(session_id="session1", namespace="default")
    other_session = base_manifest(session_id="session2", namespace="default")
    other_ns = base_manifest(session_id="session1", namespace="other")
    assert validator.validate(other_session, active).result == CompatibilityResult.NAMESPACE_DENIED
    assert validator.validate(other_ns, active).result == CompatibilityResult.NAMESPACE_DENIED
