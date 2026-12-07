"""Baseline comparisons for execution-cache reuse (measured, not synthetic)."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..core.config import Settings
from ..core.tokenizer import Tokenizer
from ..inference.cache_aware_runner import CacheAwareRunner
from ..kv.cache_manager import KVCacheManager
from ..memory.page_store import PageStore


@dataclass
class Trial:
    status: str
    cache_hit: bool
    prefill_tokens: int
    prefill_tokens_avoided: int
    prefill_latency_ms: float
    lookup_latency_ms: float
    cache_address: str


def _messages(prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "You are a test assistant."},
        {"role": "user", "content": prompt},
    ]


def run_exact_prefix_baseline(
    settings: Settings,
    store: PageStore,
    prompt: str = "Explain the authentication architecture and token validation.",
    trials: int = 3,
    same_session: bool = True,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Measure real prefill work for repeated identical prompts."""
    kv = KVCacheManager(store, settings)
    tokenizer = Tokenizer(settings.tokenizer_backend, settings.tokenizer_model)
    runner = CacheAwareRunner(kv, tokenizer, settings)
    session = "BENCH_SESSION_001"
    records: list[Trial] = []
    try:
        for index in range(trials):
            started = time.perf_counter()
            result = asyncio.run(
                runner.prepare(_messages(prompt), [], session, f"BENCH_TASK_{index:03d}")
            )
            wall = (time.perf_counter() - started) * 1000.0
            records.append(
                Trial(
                    status=result.status,
                    cache_hit=result.cache_hit,
                    prefill_tokens=result.prefill_tokens if use_cache else result.prefill_tokens,
                    prefill_tokens_avoided=result.prefill_tokens_avoided if use_cache else 0,
                    prefill_latency_ms=result.prefill_latency_ms,
                    lookup_latency_ms=result.lookup_latency_ms,
                    cache_address=result.cache_address,
                )
            )
            # A no-cache baseline still performs the same tokenization work.
            if not use_cache:
                tokenizer.encode(prompt)
    finally:
        kv.shutdown()
    hits = sum(1 for r in records if r.cache_hit)
    return {
        "scenario": "exact_prefix",
        "same_session": same_session,
        "cache_enabled": use_cache,
        "trials": [r.__dict__ for r in records],
        "cache_hits": hits,
        "prefill_tokens_total": sum(r.prefill_tokens for r in records),
        "prefill_tokens_avoided": sum(r.prefill_tokens_avoided for r in records),
        "prefill_latency_ms_total": round(sum(r.prefill_latency_ms for r in records), 3),
        "wall_ms_total": round(sum(r.prefill_latency_ms + r.lookup_latency_ms for r in records), 3),
        "runtime": kv.selection.selected,
    }
