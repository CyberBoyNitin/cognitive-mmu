# Migration v0.4 → v0.6

v0.6 is additive; there was no v0.5 release in this repository. All v0.1–v0.4
modules, endpoints, CLI commands and tests remain.

New SQLite tables created with `CREATE TABLE IF NOT EXISTS`:
`media_assets`, `evidence_units`, `cross_modal_relationships`,
`multimodal_embeddings`, `multimodal_events`. New indexes cover tenant,
session, asset, modality, temporal interval and graph nodes.

New config defaults: multimodal memory and all modality engines enabled,
cross-modal graph/temporal/fusion enabled, mock embeddings enabled, size
quotas set conservatively, retrieval mode `hybrid`. Set
`ENABLE_MULTIMODAL_MEMORY=false` to run the v0.4 behaviour unchanged.

`CognitiveMMUSystem` exposes `system.multimodal`. New CLI group:
`python -m app.main multimodal ...`. New API group: `/multimodal/*`.
Uploaded media is stored under `CMMU_MEDIA_STORAGE_PATH`, not in SQLite blobs.
