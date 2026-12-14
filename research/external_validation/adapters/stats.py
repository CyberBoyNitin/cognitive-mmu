"""Statistical summaries computed from recorded observations."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {"n": 0, "mean": 0.0, "median": 0.0, "std": 0.0, "ci95": 0.0}
    ordered = sorted(values)
    n = len(ordered)
    mean = sum(ordered) / n
    median = (
        ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2
    )
    std = math.sqrt(sum((v - mean) ** 2 for v in ordered) / (n - 1)) if n > 1 else 0.0
    ci95 = 1.96 * std / math.sqrt(n) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(mean, 6),
        "median": round(median, 6),
        "std": round(std, 6),
        "ci95": round(ci95, 6),
        "min": round(ordered[0], 6),
        "max": round(ordered[-1], 6),
    }


def cohens_d(first: list[float], second: list[float]) -> float:
    if len(first) < 2 or len(second) < 2:
        return 0.0
    m1, m2 = sum(first) / len(first), sum(second) / len(second)
    s1 = math.sqrt(sum((v - m1) ** 2 for v in first) / (len(first) - 1))
    s2 = math.sqrt(sum((v - m2) ** 2 for v in second) / (len(second) - 1))
    pooled = math.sqrt((s1 * s1 + s2 * s2) / 2)
    return round((m1 - m2) / pooled, 6) if pooled else 0.0


def aggregate(observations: list[dict[str, Any]], keys: list[str]) -> dict[str, Any]:
    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for obs in observations:
        label = str(obs.get("condition", obs.get("system", "all")))
        for key in keys:
            value = obs.get("metrics", {}).get(key)
            if isinstance(value, (int, float)):
                grouped[label][key].append(float(value))
    return {
        label: {key: summarize(values) for key, values in metrics.items()}
        for label, metrics in grouped.items()
    }
