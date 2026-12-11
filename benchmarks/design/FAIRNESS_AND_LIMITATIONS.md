# Fairness and Limitations

- **No unsupported baselines:** Mem0/Letta and native KV runtimes are not installed; they are reported as `untested`, never assigned synthetic numbers.
- **No provider mismatch:** all systems use the same model/provider per experiment. MockModel results measure memory mechanics, not reasoning quality.
- **Equal information exposure:** full-context may only be used when the corpus fits; otherwise its row is `not applicable`.
- **Retrieval budget parity:** top-K and token budget are fixed for all baselines.
- **Mock extraction limitation:** multimodal results use deterministic mock adapters; they test memory plumbing, not vision/speech accuracy.
- **Verification meaning:** source integrity and evidence consistency are not factual truth; answer correctness is measured separately.
- **Local distributed fabric:** no network latency or multi-node failure modes can be measured here.
- **License risk:** public dataset cards report unspecified licenses; results using them stay internal until reviewed.
- **Existing JSON results:** preliminary implementation checks, not scientific comparisons.
- **Negative results are expected:** experiments must be able to show CMMU worse than simpler systems (RQ8).

No performance improvement is claimed in this design phase.
