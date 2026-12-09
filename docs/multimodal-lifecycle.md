# Multimodal Memory Lifecycle v0.6

1. **Validate** — filename extension, size, MIME/magic bytes; remote URLs denied by default.
2. **Register** — immutable original asset, SHA-256 checksum, filesystem location.
3. **Allocate** — evidence units for original media and derived representations.
4. **Derive** — metadata, crops, segments, transcripts, figures, tables; each links to its parent.
5. **Embed** — modality-specific mock encoders with explicit encoder id/version; shared-space only for compatible text encoders.
6. **Relate** — cross-modal edges with origin and verification state; model suggestions unverified.
7. **Temporalize** — distinguish event, capture, ingestion, observation and transcription times.
8. **Retrieve** — lexical + temporal + graph + modality-specific signals with RRF.
9. **Fuse** — assign evidence roles, keep contradictions visible, abstain when empty.
10. **Compile** — token-bounded references for the active context.
11. **Consolidate** — governed v0.4 proposals with provenance; no auto-trust.
12. **Forget** — asset deletion removes evidence, graph references, embeddings and derived entries; deletion audit contains no payload.

Original media remains authoritative at every step.
