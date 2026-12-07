# Runtime Integrations

## Selection

`select_runtime()` reads `KV_RUNTIME` (`mock` default) and calls each adapter's
`get_capabilities()`. If the requested backend is unavailable or has no usable
reuse capability, the system falls back to the mock adapter and records the
reason in `/kv/capabilities`. No capability is inferred from a class merely
being present.

## Mock

Default for development/CI. Real state machine, real byte accounting, real
file-backed NVMe tier, simulated computation and simulated GPU capacity. It is
never reported as GPU latency.

## Transformers

Uses `AutoModelForCausalLM`, supported `DynamicCache` APIs, and explicit
signature detection for `cache=` versus `past_key_values=`. The adapter:
builds exact manifests from model/tokenizer configuration and a real weight
fingerprint, runs prefill, stores cache state in-process, verifies a hit by
continuing from the same state, and releases it safely. It does **not**
serialize raw tensors or claim cross-version cache portability. Default test
model: `sshleifer/tiny-gpt2` (small, CPU-only).

## vLLM / LMCache

Adapters inspect installed packages and versions and report capabilities. They
do not manipulate private scheduler internals, memory pointers or undocumented
block IDs. Actual prefix caching/offloading must be configured through the
runtime's own documented interfaces; no such hardware path was available in
this build, so no performance result is claimed for them.

## Adding a backend

Implement `KVCacheAdapter`, report capabilities explicitly, register exact
manifest comparison rules, and add a narrow compatibility test. Do not enable
arbitrary block relocation or position transforms without independent
validation.
