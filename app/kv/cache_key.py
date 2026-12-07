"""Deterministic cryptographic cache keys with explicit namespace scoping."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CacheKeySpec:
    """Documents exactly what enters a cache key."""

    includes: tuple[str, ...] = (
        "token_ids", "prefix_ids", "position_ids", "model_fingerprint",
        "tokenizer_fingerprint", "manifest_fingerprint", "namespace",
        "tenant", "session", "application", "isolation", "prompt_template_version",
    )
    excludes: tuple[str, ...] = (
        "embedding_similarity", "semantic_descriptor_similarity", "raw_text_alone",
    )

    def to_dict(self) -> dict[str, Any]:
        return {"includes": list(self.includes), "excludes": list(self.excludes)}


class CacheKeyBuilder:
    SPEC = CacheKeySpec()

    @staticmethod
    def token_fingerprint(token_ids: Sequence[int]) -> str:
        return sha256_text(canonical_json({"token_ids": list(token_ids)}))

    @staticmethod
    def prefix_fingerprint(prefix_ids: Sequence[int], block_ids: Sequence[int]) -> str:
        """Block identity includes the exact prefix that preceded it."""
        return sha256_text(
            canonical_json({"prefix_ids": list(prefix_ids), "block_ids": list(block_ids)})
        )

    @staticmethod
    def position_fingerprint(position_ids: Sequence[int]) -> str:
        return sha256_text(canonical_json({"position_ids": list(position_ids)}))

    @classmethod
    def build(
        cls,
        *,
        token_ids: Sequence[int],
        prefix_ids: Sequence[int],
        position_ids: Sequence[int],
        manifest_fingerprint: str,
        namespace: str = "default",
        tenant: str = "default",
        session: str = "",
        application: str = "cmmu",
        isolation: str = "default",
        prompt_template_version: str = "v1",
    ) -> str:
        payload = {
            "token_ids": list(token_ids),
            "prefix_ids": list(prefix_ids),
            "position_ids": list(position_ids),
            "manifest_fingerprint": manifest_fingerprint,
            "namespace": namespace,
            "tenant": tenant,
            "session": session,
            "application": application,
            "isolation": isolation,
            "prompt_template_version": prompt_template_version,
            "key_version": 1,
        }
        return "KEY_" + sha256_text(canonical_json(payload))

    @classmethod
    def from_mapping(cls, spec: Mapping[str, Any]) -> str:
        return cls.build(**dict(spec))
