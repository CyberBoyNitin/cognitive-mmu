# Cognitive MMU v0.3 — KV Cache Benchmark Report

Generated: 2026-12-07T05:25:22
Runtime: mock

Deterministic mock adapter: real byte accounting, file-backed NVMe, real lifecycle transitions. Simulated GPU timing is never reported as hardware latency.

## exact_prefix

- Trials: 3; hits: 2
- Prefill tokens recomputed: 18; avoided: 36

## baseline_comparison

- CMMU managed: hits 2, prefill avoided 36, latency 0.103 ms
- Recompute only: tokens 54, latency 0.099 ms

## hierarchy

- gpu_to_cpu: completed, 544 bytes, 61.787 ms
- cpu_to_gpu: completed, 544 bytes, 66.214 ms
- cpu_to_nvme: completed, 544 bytes, 64.095 ms
- nvme_to_cpu: completed, 544 bytes, 59.909 ms

## semantic_materialization

- identical_context_hit: True
- different_session_hit: False
- changed_prefix_hit: False

## long_horizon

- Turns: 5; hits: 0
- Prefill tokens: 175; avoided: 0
- Predictive KV prefetch: []

## integrity

- Partial write rejected: True
- Restore status: failed
- Safe recompute: prefill_computed
- Position verdict: {'result': 'POSITION_INCOMPATIBLE', 'reasons': ['position range 10-20 != 0-16', 'RoPE/position identity mismatch; recompute prefill'], 'reusable': False}

## memory_pressure

- Admission rejections: 6
- CPU used/capacity: 288/512
- Eviction candidate: {'cache_address': 'CMMU_KV_000001', 'tier': 'L2_CPU', 'value': 0.65974, 'components': {'expected_reuse': 0.0, 'task_relevance': 0.0, 'historical_reuse': 0.0, 'reload_cost': 0.5625, 'size_efficiency': 0.4375, 'staleness': 0.012871, 'storage_pressure': 0.0}, 'reason': 'lowest_cache_value'}
