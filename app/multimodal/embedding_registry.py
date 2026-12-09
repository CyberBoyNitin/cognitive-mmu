"""Modality-specific embeddings with explicit encoder identity (mock-safe)."""
from __future__ import annotations

import hashlib
import math
from typing import Any

from ..core.config import Settings
from ..memory.page import utc_now
from ..memory_lifecycle.store import LifecycleStore

ENCODERS = {
    "text": ("mock-text-encoder-v1", True),
    "code": ("mock-text-encoder-v1", True),
    "image": ("mock-image-encoder-v1", False),
    "audio": ("mock-audio-encoder-v1", False),
    "video": ("mock-video-encoder-v1", False),
    "structured": ("mock-structured-encoder-v1", True),
}


class EmbeddingRegistry:
    """Never compares vectors from unrelated encoders."""

    def __init__(self, store: LifecycleStore, settings: Settings | None = None) -> None:
        self.store = store
        self.settings = settings or Settings()
        self.dimension = 32

    def enabled(self, modality: str) -> bool:
        flag = {
            "image": self.settings.enable_image_embeddings,
            "audio": self.settings.enable_audio_embeddings,
            "video": self.settings.enable_video_embeddings,
        }.get(modality, True)
        return bool(flag)

    def embed(self, evidence_id: str, modality: str, text: str) -> dict[str, Any] | None:
        if not self.enabled(modality):
            return None
        encoder_id, shared = ENCODERS.get(modality, (f"mock-{modality}-v1", False))
        digest = hashlib.sha256(f"{encoder_id}|{text}".encode("utf-8")).digest()
        vector = [
            round((digest[i] - 127.5) / 127.5, 6)
            for i in range(self.dimension)
        ]
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        vector = [round(v / norm, 6) for v in vector]
        embedding_id = f"EMB_{self.store.next_sequence('multimodal_embedding'):06d}"
        record = {
            "embedding_id": embedding_id,
            "evidence_id": evidence_id,
            "modality": modality,
            "encoder_id": encoder_id,
            "encoder_version": "1.0",
            "dimension": self.dimension,
            "normalization": "l2",
            "similarity_metric": "cosine",
            "vector_json": vector,
            "shared_space": int(shared),
            "created_at": utc_now(),
        }
        self.store.insert("multimodal_embeddings", **record)
        return record

    def get(self, embedding_id: str) -> dict[str, Any] | None:
        return self.store.get("multimodal_embeddings", "embedding_id", embedding_id)

    def similarity(self, first_id: str, second_id: str) -> float | None:
        a = self.get(first_id)
        b = self.get(second_id)
        if a is None or b is None:
            return None
        if a["encoder_id"] != b["encoder_id"] and not (a["shared_space"] and b["shared_space"]):
            return None
        va, vb = a["vector_json"], b["vector_json"]
        return round(sum(x * y for x, y in zip(va, vb)), 6)

    def search(self, modality: str, text: str, top_k: int = 8) -> list[dict[str, Any]]:
        probe = hashlib.sha256(f"{ENCODERS.get(modality, ('x', False))[0]}|{text}".encode()).digest()
        vector = [(probe[i] - 127.5) / 127.5 for i in range(self.dimension)]
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        vector = [v / norm for v in vector]
        scored = []
        for row in self.store.rows("multimodal_embeddings", {"modality": modality}, limit=5000):
            score = sum(x * y for x, y in zip(vector, row["vector_json"]))
            scored.append({**row, "score": round(score, 6)})
        scored.sort(key=lambda r: (-r["score"], r["embedding_id"]))
        return scored[:top_k]
