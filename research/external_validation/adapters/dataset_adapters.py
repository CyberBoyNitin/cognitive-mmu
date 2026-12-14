"""Deterministic dataset adapters with leakage-safe splits."""
from __future__ import annotations

import hashlib
from typing import Any


def split_for(identifier: str, seed: int) -> str:
    value = int(hashlib.sha256(f"{identifier}|{seed}".encode()).hexdigest()[:8], 16) % 10
    if value < 7:
        return "train"
    if value < 9:
        return "dev"
    return "test"


def _attach_split(item: dict[str, Any], seed: int) -> dict[str, Any]:
    identifier = str(
        item.get("question_id") or item.get("dialogue_id")
        or item.get("question") or item.get("memory_id", "unknown")
    )
    return {**item, "split": split_for(identifier, seed), "dataset_id": identifier}


def load_longmemeval(limit: int = 30, seed: int = 7) -> list[dict[str, Any]]:
    from app.evaluation.public_datasets import load_longmemeval as load

    return [_attach_split(item, seed) for item in load(limit)]


def load_locomo(limit: int = 30, seed: int = 7) -> list[dict[str, Any]]:
    from app.evaluation.public_datasets import load_locomo as load

    return [_attach_split(item, seed) for item in load(limit)]


def load_memoryagentbench(limit: int = 30, seed: int = 7) -> list[dict[str, Any]]:
    from app.evaluation.public_datasets import load_memoryagentbench as load

    return [_attach_split(item, seed) for item in load(limit)]


def load_synthetic_memory(seed: int = 7, count: int = 24, limit: int | None = None) -> list[dict[str, Any]]:
    count = limit or count
    """Facts with known relevance labels; no external data licensing concerns."""
    terms = ["postgres", "fastapi", "redis", "jwt", "kafka", "sqlite"]
    items = []
    for index in range(count):
        term = terms[index % len(terms)]
        session = f"S{index // 4:02d}"
        items.append(
            {
                "dataset_id": f"SYN_{index:03d}",
                "question": f"What does the project use for {term}?",
                "answer": f"Project uses {term}",
                "context": f"Project uses {term} in module {index}",
                "relevant": f"FACT_{index:03d}",
                "session": session,
                "split": split_for(f"SYN_{index:03d}", seed),
            }
        )
    return items


LOADERS = {
    "longmemeval": load_longmemeval,
    "locomo": load_locomo,
    "memoryagentbench": load_memoryagentbench,
    "synthetic": load_synthetic_memory,
}
