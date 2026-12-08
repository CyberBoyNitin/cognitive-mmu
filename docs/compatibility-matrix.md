# Compatibility Matrix (measured, not aspirational)

Environment used for this build: Python 3.14, PyTorch 2.14.0+cpu,
Transformers 5.26.0, CPU-only (`torch.cuda.is_available() == False`).
vLLM and LMCache installation was attempted with
`pip install --only-binary=:all: vllm lmcache`; no binary wheels exist for this
Windows/Python 3.14 host, so their adapters perform capability detection only
and report `unavailable`. This is a platform limitation, not a missing adapter.

| Runtime / model | Prefill | In-process cache reuse | CPU offload (supported API) | NVMe offload | Export/import | Notes |
|---|---|---|---|---|---|---|
| `mock` | simulated hashing work | yes | yes (CMMU storage tiers) | yes, file-backed | limited | No GPU timing claimed |
| `transformers` / `sshleifer/tiny-gpt2` | yes, real CPU forward with `DynamicCache` | yes, same process + same manifest | yes, via documented `DynamicCache.offload(layer_idx)`; `prefetch()` needs a CUDA stream | no | unsupported | Narrow model matrix only |
| `vllm` | not tested | capability detection only | native connectors not validated | no | unsupported | Package absent |
| `lmcache` | not tested | capability detection only | not validated | no | runtime-managed | Package absent |

Compatibility verdicts implemented: `EXACT_MATCH`, `SUPPORTED_CONVERSION`
(reserved; no conversions registered), `POSITION_INCOMPATIBLE`,
`MODEL_INCOMPATIBLE`, `TOKENIZER_INCOMPATIBLE`, `DTYPE_INCOMPATIBLE`,
`LAYOUT_INCOMPATIBLE`, `ADAPTER_INCOMPATIBLE`, `BACKEND_UNSUPPORTED`,
`VERSION_INCOMPATIBLE`, `NAMESPACE_DENIED`.

Only `EXACT_MATCH` is reusable in v0.3. Tensor shape equality never establishes
compatibility. RoPE/position mismatches are rejected and prefill is recomputed.
