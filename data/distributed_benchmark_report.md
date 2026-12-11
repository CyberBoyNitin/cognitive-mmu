# Cognitive MMU v0.8 Distributed Benchmarks

- local_only: retrieved=False, unauthorized_prevented=True, conflict=None, retrieval_ms=29.211
- shared_no_coordination: retrieved=True, unauthorized_prevented=True, conflict=None, retrieval_ms=28.423
- coordinated: retrieved=True, unauthorized_prevented=True, conflict=CONTRADICTORY_FACT, retrieval_ms=32.094
- ablation ['governance']: authorized_read=False
- ablation ['synchronization']: authorized_read=False
- ablation ['conflict_resolution']: authorized_read=False
- ablation ['scheduler']: authorized_read=False