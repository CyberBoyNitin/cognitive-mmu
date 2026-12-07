# Cognitive MMU v0.3 — KV Cache Benchmark Report

Generated: 2026-12-07T04:35:12
Runtime: mock

Deterministic mock adapter: real byte accounting, file-backed NVMe, real lifecycle transitions. Simulated GPU timing is never reported as hardware latency.

## exact_prefix

- Trials: 3; hits: 2
- Prefill tokens recomputed: 18; avoided: 36

## hierarchy

- gpu_to_cpu: completed, 544 bytes, 60.162 ms
- cpu_to_gpu: completed, 544 bytes, 1285.551 ms
- cpu_to_nvme: completed, 544 bytes, 65.532 ms
- nvme_to_cpu: completed, 544 bytes, 60.64 ms

## semantic_materialization

- identical_context_hit: True
- different_session_hit: False
- changed_prefix_hit: False

## integrity

- Partial write rejected: True
- Restore status: failed
- Safe recompute: prefill_computed
- Position verdict: {'result': 'POSITION_INCOMPATIBLE', 'reasons': ['position range 10-20 != 0-16', 'RoPE/position identity mismatch; recompute prefill'], 'reusable': False}

## memory_pressure

- Admission rejections: 6
- CPU used/capacity: 288/512
- Eviction candidate: {'cache_address': 'CMMU_KV_000001', 'tier': 'L2_CPU', 'value': 0.662985, 'components': {'expected_reuse': 0.0, 'task_relevance': 0.0, 'historical_reuse': 0.0, 'reload_cost': 0.5625, 'size_efficiency': 0.4375, 'staleness': 0.008236, 'storage_pressure': 0.0}, 'reason': 'lowest_cache_value'}
