# Architecture v0.6 — Multimodal Temporal Cognitive Memory

v0.6 adds a **Multimodal Cognitive Memory Controller (MCMC)** on top of the
existing Cognitive Memory Controller, semantic paging, predictive memory, KV
execution memory and governance. It does not duplicate those systems.

## Core model

Every ingested source becomes one or more canonical **Evidence Units** linked
to an immutable **MediaAsset**. Original media is stored on the filesystem with
SQLite metadata references; it is never replaced by captions, transcripts or
summaries. Derived representations always link back to the original via
`parent_evidence_id`, `source_hash` and provenance metadata.

L1 active context contains only evidence references and short excerpts. L2
holds hot representations; L3 holds originals and durable metadata.

## Subsystems

- `asset_registry` — exact checksum deduplication, verification, deletion.
- `allocator` — modality-aware evidence unit creation.
- `image_memory` — dimensions, mock crops/descriptions/OCR (labelled unverified), embeddings.
- `audio_memory` — duration segmentation, timestamped segments, mock transcripts.
- `video_memory` — temporal scenes, sampled frames, time-range retrieval, audio alignment.
- `document_memory` — PDF pages, table lines, figure references.
- `cross_modal_graph` — provenance-bearing relationships across assets, evidence and entities.
- `embedding_registry` — modality-specific mock encoders; vectors from unrelated encoders are never compared.
- `cross_modal_retrieval` — query understanding, modality detection, temporal constraints, graph expansion, RRF fusion.
- `evidence_fusion` — evidence roles (direct observation vs transcript vs model inference), contradiction visibility, grounded answers.
- `temporal_memory` — EVENT/CAPTURE/INGESTION/OBSERVATION/TRANSCRIPTION time separation.
- `multimodal_consolidation` — v0.4-governed proposals, never auto-trusted.
- `prefetch` — bounded speculative neighboring evidence.
- `context_compiler` — token-counted references only; no raw media or invented media token costs.
- `security` — upload validation, size/MIME limits, SSRF-deny-by-default.

## Vertical slice

`python -m app.main multimodal benchmark` ingests a PDF specification, two
product photos, a video and an audio recording, builds cross-modal
relationships, answers a cross-modal question with evidence roles, and reports
asset/evidence/temporal metrics from real runtime state.

## Boundaries

Mock extraction is labelled; no real person identification, no universal
cross-modal embedding space, no zero-loss summarization, no raw-media
replacement and no bypass of v0.3 cache compatibility rules.
