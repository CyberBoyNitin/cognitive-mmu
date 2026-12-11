# Cognitive MMU v0.9 Integrity Benchmarks

- standard_semantic: precision=0.50, false_accept=1.00, outdated_detected=False, latency_ms=0.013
- governed_provenance: precision=0.50, false_accept=1.00, outdated_detected=False, latency_ms=3.301
- trust_aware: precision=1.00, false_accept=0.00, outdated_detected=True, latency_ms=1214.961
- ablation ['verification']: states={'UNVERIFIED': 5, 'CONFLICTED': 1}
- ablation ['temporal']: states={'VERIFIED': 1, 'UNVERIFIED': 4, 'CONFLICTED': 1}
- ablation ['drift']: states={'VERIFIED': 1, 'UNVERIFIED': 5}
- ablation ['quarantine']: states={'VERIFIED': 1, 'UNVERIFIED': 4, 'CONFLICTED': 1}