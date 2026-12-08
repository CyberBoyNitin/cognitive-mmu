# Cognitive MMU v0.4 Memory Benchmarks

- A_longmem: facts=2, conflict_category=TEMPORAL_UPDATE, superseded=True, cross_session_recall=True, temporal_reasoning=True, retrieval_results=4
- B_locomo: sessions=3, retrieval_results=3, multi_session_facts=3, episodes=0
- C_memoryagentbench: retrieval_accuracy=True, test_time_learning=False, long_range=True, selective_forgetting=ARCHIVE
- D_consolidation_quality: candidates=2, approved=1, semantic_facts=0, procedures=0, false_procedure_creation=0
- E_contradiction: categories=['DIRECT_CONTRADICTION', 'SCOPE_DIFFERENCE'], incorrect_overwrite_rate=0, provenance_preserved=False, history=2
- F_poisoning: detected_flags=['instruction_like_text:ignore previous instructions', 'instruction_like_text:officially approved', 'repetition_anomaly'], candidates=1, approved=1, trusted_facts=0, unauthorized_share=False, poisoned_memory_acceptance_rate=1.0
- G_selective_forgetting: decision={'action': 'DELETE', 'utility': 0.0, 'reasons': ['low utility']}, deleted=True, dependents_marked=True, hidden_index_results=0, audit_has_no_payload=True
- H_procedural_learning: candidate_state=CANDIDATE, validated_state=VALIDATED, reference_available=True, unsafe_reference_blocked=True
- I_consolidation_cost: modes=[{'mode': 'none', 'candidates': 0, 'approved': 0, 'latency_ms': 173.446, 'facts': 0}, {'mode': 'immediate', 'candidates': 2, 'approved': 2, 'latency_ms': 604.1, 'facts': 0}, {'mode': 'recurrence', 'candidates': 2, 'approved': 2, 'latency_ms': 591.517, 'facts': 0}, {'mode': 'hybrid', 'candidates': 2, 'approved': 2, 'latency_ms': 649.232, 'facts': 0}, {'mode': 'governance', 'candidates': 2, 'approved': 1, 'latency_ms': 397.544, 'facts': 0}]