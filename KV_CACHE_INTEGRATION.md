# KV Cache Integration

`runtime.execution` exposes the v0.3 KV manager. Caches have strict manifests:
model identity/revision, tokenizer, layer/head configuration, dtype, layout,
RoPE, positions, runtime version and cache format. Incompatible caches are
rejected and prefill is recomputed.

Supported here: mock hierarchical tiers with real byte accounting and
file-backed NVMe simulation; Transformers in-process `DynamicCache` reuse.
Unsupported on this host: GPU hardware metrics, vLLM and LMCache (no binary
wheels for Windows/Python 3.14). Capability reports say so explicitly.
