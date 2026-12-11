# v0.9 API Reference

All v0.1–v0.8 endpoints remain unchanged.

REST: `POST /integrity/memories`, `GET /integrity/memories`,
`POST /integrity/evidence`, `POST /integrity/verify`, `POST /integrity/drift`,
`POST /integrity/retrieve`, `POST /integrity/revalidate?memory_id=...`,
`POST /integrity/process-due`, `POST /integrity/quarantine`,
`POST /integrity/restore`, `GET /integrity/inspect/{memory_id}`,
`GET /integrity/status`, `GET /integrity/events`, `POST /integrity/benchmark`.

Python SDK: `app.integrity.controller.MemoryIntegrityController` with
`register_memory`, `add_evidence`, `verify`, `detect_drift`, `retrieve`,
`schedule_revalidation`, `quarantine`, `restore`, `explain`, `status`.

CLI: `python -m app.main integrity status|verify|inspect|retrieve|quarantine|restore|drift|schedule|benchmark`.
