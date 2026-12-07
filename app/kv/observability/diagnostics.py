"""Human-readable execution-memory snapshot from measured state only."""
from __future__ import annotations

from typing import Any


def format_execution_memory(state: dict[str, Any]) -> str:
    tiers = state.get("tiers", {})
    cache = state.get("cache", {})
    transfers = state.get("transfers", {})
    lines = [
        "COGNITIVE MMU — EXECUTION MEMORY",
        "",
        "L1 GPU",
        f"  Capacity: {_fmt_capacity(tiers, 'L1_GPU')}",
        f"  Used: {_fmt_used(tiers, 'L1_GPU')}",
        f"  Active KV objects: {_fmt_count(tiers, 'L1_GPU')}",
        "",
        "L2 CPU",
        f"  Capacity: {_fmt_capacity(tiers, 'L2_CPU')}",
        f"  Used: {_fmt_used(tiers, 'L2_CPU')}",
        f"  Hot objects: {_fmt_count(tiers, 'L2_CPU')}",
        "",
        "L3 NVMe",
        f"  Capacity: {_fmt_capacity(tiers, 'L3_NVME')}",
        f"  Used: {_fmt_used(tiers, 'L3_NVME')}",
        f"  Cold objects: {_fmt_count(tiers, 'L3_NVME')}",
        "",
        "CACHE STATISTICS",
        f"  Cache hits: {cache.get('hits', 0)}",
        f"  Cache misses: {cache.get('misses', 0)}",
        f"  Restores: {transfers.get('completed', 0)}",
        f"  Invalidations: {cache.get('events', {}).get('KV_CACHE_INVALIDATED', 0)}",
        "",
        "TRANSFER STATISTICS",
    ]
    by_direction = transfers.get("by_direction", {})
    for direction in sorted(by_direction):
        bucket = by_direction[direction]
        lines.append(
            f"  {direction}: {bucket['count']} transfers, {bucket['bytes']} bytes, "
            f"{round(bucket['total_ms'], 3)} ms"
        )
    if not by_direction:
        lines.append("  (no completed transfers)")
    note = state.get("note")
    if note:
        lines.extend(["", f"Note: {note}"])
    return "\n".join(lines)


def _fmt_capacity(tiers: dict[str, Any], key: str) -> str:
    value = tiers.get(key, {}).get("capacity_bytes")
    return f"{value:,} bytes" if value is not None else "runtime-managed (not invented)"


def _fmt_used(tiers: dict[str, Any], key: str) -> str:
    return f"{tiers.get(key, {}).get('used_bytes', 0):,} bytes"


def _fmt_count(tiers: dict[str, Any], key: str) -> str:
    return str(tiers.get(key, {}).get("objects", 0))
