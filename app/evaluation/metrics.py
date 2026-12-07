"""Metric helpers for reproducible benchmark reporting."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Iterable


def marker_accuracy(expected: Iterable[str], answer: str) -> float:
    markers = list(expected)
    if not markers:
        return 1.0
    hits = sum(1 for marker in markers if marker.lower() in answer.lower())
    return hits / len(markers)


def precision_recall(expected_ids: Iterable[str], retrieved_ids: Iterable[str]) -> tuple[float, float]:
    expected = set(expected_ids)
    retrieved = list(retrieved_ids)
    if not expected:
        return 0.0, 0.0
    hits = len(expected & set(retrieved))
    precision = hits / len(retrieved) if retrieved else 0.0
    recall = hits / len(expected)
    return precision, recall


@dataclass
class Timed:
    start: float = field(default_factory=time.perf_counter)

    @property
    def ms(self) -> float:
        return (time.perf_counter() - self.start) * 1000.0


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "mean": 0.0, "max": 0.0, "min": 0.0}
    return {
        "count": len(values),
        "mean": sum(values) / len(values),
        "max": max(values),
        "min": min(values),
    }
