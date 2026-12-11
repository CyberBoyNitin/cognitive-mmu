"""FastAPI surface. Bind to 127.0.0.1 by default (see app.main serve)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from ..core.exceptions import CognitiveMMUError, InvalidPageIdError, PageNotFoundError
from ..system import CognitiveMMUSystem

router = APIRouter()


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=8, ge=1, le=100)


class ChatRequest(BaseModel):
    task: str = Field(min_length=1)
    conversation: list[dict[str, str]] = Field(default_factory=list)


class IngestPathRequest(BaseModel):
    path: str


class PredictRequest(BaseModel):
    task: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=50)


def _system(request: Request) -> CognitiveMMUSystem:
    return request.app.state.system


def _safe_document_path(system: CognitiveMMUSystem, path: str) -> Path:
    base = system.settings.documents_dir.resolve()
    candidate = Path(path).expanduser()
    candidate = (base / candidate if not candidate.is_absolute() else candidate).resolve()
    if candidate != base and base not in candidate.parents:
        raise HTTPException(
            status_code=400, detail="Path must be inside the configured documents directory"
        )
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"Document not found: {candidate.name}")
    return candidate


@router.get("/health")
async def health(request: Request) -> dict[str, Any]:
    system = _system(request)
    return {
        "status": "ok",
        "product": "Cognitive MMU v0.1",
        "tokenizer": system.tokenizer.info(),
        "storage": system.store.stats(),
    }


@router.post("/documents/ingest")
async def ingest_document(
    request: Request, file: UploadFile | None = File(default=None)
) -> dict[str, Any]:
    system = _system(request)
    try:
        if file is not None:
            content = (await file.read()).decode("utf-8")
            result = system.manager.allocate_page(content, source_name=file.filename or "upload")
        else:
            payload = await request.json()
            path = str(payload.get("path", ""))
            if not path:
                raise InvalidPageIdError("Provide 'path' or an uploaded file")
            candidate = _safe_document_path(system, path)
            result = system.manager.ingest_file(candidate)
        return result.to_dict()
    except (UnicodeDecodeError, CognitiveMMUError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/documents")
async def list_documents(request: Request) -> dict[str, Any]:
    documents = _system(request).manager.list_documents()
    return {"documents": documents, "count": len(documents)}


@router.get("/memory/pages")
async def list_pages(
    request: Request, limit: int = 200, offset: int = 0
) -> dict[str, Any]:
    pages = _system(request).manager.list_pages()
    selected = pages[offset : offset + limit]
    return {
        "total": len(pages),
        "offset": offset,
        "limit": limit,
        "pages": [p.summary() for p in selected],
    }


@router.get("/memory/state")
async def memory_state(request: Request) -> dict[str, Any]:
    return _system(request).manager.get_memory_state()


@router.get("/memory/page/{page_id}")
async def get_page(page_id: str, request: Request) -> dict[str, Any]:
    page = _system(request).manager.get_page(page_id)
    if page is None:
        raise HTTPException(status_code=404, detail=f"Unknown page: {page_id}")
    return page.to_dict()


@router.post("/memory/search")
async def search(request: Request, body: SearchRequest) -> dict[str, Any]:
    engine = _system(request).manager.retrieval
    results = engine.search_pages(body.query, body.top_k)
    return {
        "query": body.query,
        "method": engine.info()["method"],
        "latency_ms": round(engine.last_latency_ms, 3),
        "results": [r.to_dict() for r in results],
    }


@router.post("/memory/fetch/{page_id}")
async def fetch_page(page_id: str, request: Request, query: str = "") -> dict[str, Any]:
    result = _system(request).manager.fetch_page(page_id, query=query)
    return result.to_dict()


@router.post("/memory/pin/{page_id}")
async def pin_page(page_id: str, request: Request) -> dict[str, Any]:
    try:
        _system(request).manager.pin_page(page_id)
    except CognitiveMMUError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"page_id": page_id, "is_pinned": True}


@router.post("/memory/unpin/{page_id}")
async def unpin_page(page_id: str, request: Request) -> dict[str, Any]:
    _system(request).manager.unpin_page(page_id)
    return {"page_id": page_id, "is_pinned": False}


@router.post("/chat")
async def chat(request: Request, body: ChatRequest) -> dict[str, Any]:
    system = _system(request)
    result = await system.inference.run(body.task, body.conversation)
    return result.to_dict()


@router.get("/memory/events")
async def events(request: Request, event_type: str | None = None, limit: int = 50):
    return {"events": _system(request).manager.get_events(event_type, limit)}


# --- v0.2 endpoints -------------------------------------------------------
@router.post("/memory/predict")
async def predict(request: Request, body: PredictRequest) -> dict[str, Any]:
    manager = _system(request).manager
    representation = manager.planner.plan(body.task)
    manager.current_task_id = representation.task_id
    predictions = manager.predictor.predict_next_pages(
        representation, manager.active.keys(),
        session_id=manager.session_id, top_k=body.top_k,
    )
    return {
        "task": representation.to_dict(),
        "predictions": [p.to_dict() for p in predictions],
    }


@router.get("/memory/prefetch/queue")
async def prefetch_queue(request: Request) -> dict[str, Any]:
    return {"queue": _system(request).manager.prefetcher.get_prefetch_queue()}


@router.post("/memory/prefetch/{page_id}")
async def prefetch_page(page_id: str, request: Request) -> dict[str, Any]:
    manager = _system(request).manager
    status = manager.prefetch_into_l2(
        page_id,
        {
            "reason": "manual_prefetch",
            "prediction_score": 1.0,
            "session_id": manager.session_id,
            "task_id": manager.current_task_id,
        },
    )
    return {"page_id": page_id, "status": status}


@router.get("/memory/predictions")
async def predictions(request: Request, task_id: str | None = None) -> dict[str, Any]:
    manager = _system(request).manager
    return {"predictions": manager.predictor.get_predictions(task_id=task_id)}


@router.get("/memory/graph/statistics")
async def graph_statistics(request: Request) -> dict[str, Any]:
    return _system(request).manager.get_graph_statistics()


@router.get("/memory/graph/{page_id}")
async def graph_page(page_id: str, request: Request) -> dict[str, Any]:
    manager = _system(request).manager
    if manager.get_page(page_id) is None:
        raise HTTPException(status_code=404, detail=f"Unknown page: {page_id}")
    return {
        "page_id": page_id,
        "neighbors": [
            r.to_dict() for r in manager.page_graph.get_related_pages(page_id)
        ],
        "dependency_chain": manager.page_graph.get_dependency_chain(page_id),
        "lineage": manager.get_memory_lineage(page_id),
    }


@router.get("/memory/cache/statistics")
async def cache_statistics(request: Request) -> dict[str, Any]:
    return _system(request).manager.get_cache_statistics()


@router.get("/memory/learning/statistics")
async def learning_statistics(request: Request) -> dict[str, Any]:
    return _system(request).manager.get_learning_statistics()


@router.get("/memory/attention/capabilities")
async def attention_capabilities(request: Request) -> dict[str, Any]:
    return _system(request).manager.get_attention_capabilities()


# --- v0.3 execution-memory endpoints -------------------------------------
def _kv(request: Request):
    kv = getattr(_system(request), "kv", None)
    if kv is None:
        raise HTTPException(status_code=404, detail="KV cache subsystem is disabled")
    return kv


@router.get("/kv/status")
async def kv_status(request: Request) -> dict[str, Any]:
    return _kv(request).get_status()


@router.get("/kv/capabilities")
async def kv_capabilities(request: Request) -> dict[str, Any]:
    return _kv(request).capabilities()


@router.get("/kv/cache")
async def kv_list(request: Request) -> dict[str, Any]:
    kv = _kv(request)
    return {"objects": [h.to_dict() for h in kv.registry.list_objects()]}


@router.get("/kv/cache/{cache_address}/manifest")
async def kv_manifest(cache_address: str, request: Request) -> dict[str, Any]:
    kv = _kv(request)
    manifest = kv.registry.get_manifest(cache_address)
    if manifest is None:
        raise HTTPException(status_code=404, detail=f"Unknown cache address: {cache_address}")
    return manifest.to_dict()


@router.post("/kv/cache/{cache_address}/validate")
async def kv_validate(cache_address: str, request: Request) -> dict[str, Any]:
    kv = _kv(request)
    active = None
    try:
        payload = await request.json()
        if payload and payload.get("manifest"):
            from ..kv.cache_manifest import CacheManifest

            active = CacheManifest.from_dict(payload["manifest"])
    except Exception:
        active = None
    result = kv.validate_reference(cache_address, active)
    if not result["valid"] and active is None and "unknown" in result["reason"]:
        raise HTTPException(status_code=404, detail=result["reason"])
    return result


@router.get("/kv/cache/{cache_address}")
async def kv_get(cache_address: str, request: Request) -> dict[str, Any]:
    kv = _kv(request)
    metadata = kv.registry.get_cache_metadata(cache_address)
    if metadata is None:
        raise HTTPException(status_code=404, detail=f"Unknown cache address: {cache_address}")
    return metadata


@router.post("/kv/cache/{cache_address}/offload")
async def kv_offload(cache_address: str, request: Request, tier: str = "cpu") -> dict[str, Any]:
    if tier not in {"cpu", "nvme", "L2_CPU", "L3_NVME"}:
        raise HTTPException(status_code=400, detail="tier must be cpu or nvme")
    target = "L2_CPU" if tier in {"cpu", "L2_CPU"} else "L3_NVME"
    return await _kv(request).offload(cache_address, target)


@router.post("/kv/cache/{cache_address}/restore")
async def kv_restore(cache_address: str, request: Request, tier: str = "gpu") -> dict[str, Any]:
    if tier not in {"gpu", "cpu", "L1_GPU", "L2_CPU"}:
        raise HTTPException(status_code=400, detail="tier must be gpu or cpu")
    target = "L1_GPU" if tier in {"gpu", "L1_GPU"} else "L2_CPU"
    return await _kv(request).restore(cache_address, target)


@router.post("/kv/cache/{cache_address}/invalidate")
async def kv_invalidate(cache_address: str, request: Request) -> dict[str, Any]:
    return {
        "cache_address": cache_address,
        "invalidated": _kv(request).invalidate(cache_address),
    }


@router.get("/kv/transfers")
async def kv_transfers(request: Request, limit: int = 100) -> dict[str, Any]:
    return {"transfers": _kv(request).get_transfers(limit)}


@router.get("/kv/statistics")
async def kv_statistics(request: Request) -> dict[str, Any]:
    return _kv(request).get_statistics()


@router.get("/kv/events")
async def kv_events(request: Request, event_type: str | None = None, limit: int = 100):
    return {"events": _kv(request).get_events(event_type, limit)}


class KVBenchmarkRequest(BaseModel):
    scenario: str = Field(default="exact_prefix", min_length=1)
    trials: int = Field(default=2, ge=1, le=10)


@router.post("/kv/benchmark")
async def kv_benchmark(request: Request, body: KVBenchmarkRequest) -> dict[str, Any]:
    from ..evaluation.cache_benchmark import run_scenario

    import asyncio

    system = _system(request)
    return await asyncio.to_thread(
        run_scenario,
        system.settings,
        system.store,
        body.scenario,
        body.trials,
    )


# --- v0.4 cognitive memory endpoints -------------------------------------
def _cognitive(request: Request):
    controller = getattr(_system(request), "cognitive", None)
    if controller is None:
        raise HTTPException(status_code=404, detail="Cognitive memory controller unavailable")
    return controller


class CognitiveEventRequest(BaseModel):
    event_type: str = Field(min_length=1)
    content: str = Field(min_length=1)
    task_id: str | None = None
    source_reference: str = ""


class MemoryDecisionRequest(BaseModel):
    candidate_id: str
    memory_id: str = ""
    reason: str = ""


class ConflictResolveRequest(BaseModel):
    fact_a: str
    fact_b: str
    action: str = "supersede"
    reason: str = ""


class SessionRequest(BaseModel):
    user_id: str = ""
    project_id: str = ""
    tenant_id: str = "default"


class SnapshotRequest(BaseModel):
    reason: str = ""


@router.post("/cognitive/events")
async def cognitive_event(request: Request, body: CognitiveEventRequest) -> dict[str, Any]:
    return _cognitive(request).ingest_event(
        body.event_type, body.content,
        task_id=body.task_id, source_reference=body.source_reference,
    )


@router.get("/cognitive/state")
async def cognitive_state(request: Request) -> dict[str, Any]:
    return _cognitive(request).get_cognitive_state()


@router.get("/cognitive/health")
async def cognitive_health(request: Request) -> dict[str, Any]:
    return _cognitive(request).get_memory_health()


@router.post("/memory/consolidate")
async def consolidate(request: Request, task_id: str | None = None) -> dict[str, Any]:
    return {"candidates": _cognitive(request).consolidate_memory(task_id)}


@router.get("/memory/consolidation/candidates")
async def consolidation_candidates(request: Request) -> dict[str, Any]:
    return {"candidates": _cognitive(request).consolidation.candidates()}


@router.get("/memory/consolidation/history")
async def consolidation_history(request: Request) -> dict[str, Any]:
    return {"events": _system(request).store.rows("audit_events", limit=200)}


@router.get("/memory/episodic")
async def episodic(request: Request, session_id: str | None = None) -> dict[str, Any]:
    return {"episodes": _cognitive(request).episodic.list_episodes(session_id)}


@router.get("/memory/semantic")
async def semantic(request: Request, subject: str | None = None) -> dict[str, Any]:
    return {"facts": _cognitive(request).semantic.list_facts(**({"subject": subject} if subject else {}))}


@router.get("/memory/procedural")
async def procedural(request: Request, state: str | None = None) -> dict[str, Any]:
    return {"procedures": _cognitive(request).procedural.list_procedures(state)}


@router.post("/memory/validate")
async def memory_validate(request: Request, body: MemoryDecisionRequest) -> dict[str, Any]:
    controller = _cognitive(request)
    result = controller.promotion.evaluate(
        {"source_refs": ["api"], "source_type": "USER_ASSERTED"},
        {"evidence": True, "utility": 0.8, "scope": True, "reversible": True},
    )
    return {"valid": result[0], "gates": [g.__dict__ for g in result[1]]}


@router.post("/memory/approve")
async def memory_approve(request: Request, body: MemoryDecisionRequest) -> dict[str, Any]:
    return {"approved": _cognitive(request).approve_memory(body.candidate_id, body.memory_id)}


@router.post("/memory/reject")
async def memory_reject(request: Request, body: MemoryDecisionRequest) -> dict[str, Any]:
    return {"rejected": _cognitive(request).reject_memory(body.candidate_id, body.reason)}


@router.post("/memory/forget")
async def memory_forget(request: Request, body: MemoryDecisionRequest) -> dict[str, Any]:
    return {"forgotten": _cognitive(request).forget_memory(body.memory_id, body.reason)}


@router.post("/memory/archive")
async def memory_archive(request: Request, body: MemoryDecisionRequest) -> dict[str, Any]:
    return {"archived": _cognitive(request).archive_memory(body.memory_id, body.reason)}


@router.post("/memory/restore")
async def memory_restore(request: Request, body: MemoryDecisionRequest) -> dict[str, Any]:
    return {"restored": _cognitive(request).restore_memory(body.memory_id)}


@router.get("/memory/conflicts")
async def conflicts(request: Request) -> dict[str, Any]:
    return {"conflicts": _cognitive(request).conflict.get_conflict_history()}


@router.post("/memory/conflicts/resolve")
async def resolve_conflict_alias(request: Request, body: ConflictResolveRequest) -> dict[str, Any]:
    return _cognitive(request).resolve_conflict(
        body.fact_a, body.fact_b, body.action, body.reason
    )


@router.post("/memory/conflicts/{conflict_id}/resolve")
async def resolve_conflict(request: Request, conflict_id: str, body: ConflictResolveRequest) -> dict[str, Any]:
    return _cognitive(request).resolve_conflict(body.fact_a, body.fact_b, body.action, body.reason)


@router.get("/memory/lineage/{memory_id}")
async def lineage(request: Request, memory_id: str) -> dict[str, Any]:
    return _cognitive(request).lineage.get_lineage(memory_id)


@router.get("/memory/snapshots")
async def snapshots(request: Request) -> dict[str, Any]:
    return {"snapshots": _system(request).store.rows("snapshots", order="created_at DESC", limit=100)}


@router.post("/memory/snapshots")
async def create_snapshot(request: Request, body: SnapshotRequest) -> dict[str, Any]:
    return _cognitive(request).snapshots.create_snapshot(body.reason)


@router.post("/memory/snapshots/{snapshot_id}/restore")
async def restore_snapshot(request: Request, snapshot_id: str) -> dict[str, Any]:
    return {"restored": _cognitive(request).snapshots.restore_snapshot(snapshot_id)}


@router.post("/memory/sessions")
async def create_session(request: Request, body: SessionRequest) -> dict[str, Any]:
    return _cognitive(request).sessions.create_session(body.user_id, body.project_id, body.tenant_id)


@router.get("/memory/sessions/{session_id}")
async def get_session(request: Request, session_id: str) -> dict[str, Any]:
    return _cognitive(request).sessions.restore_session_context(session_id)


@router.post("/memory/sessions/{session_id}/restore")
async def restore_session(request: Request, session_id: str) -> dict[str, Any]:
    return _cognitive(request).sessions.restore_session_context(session_id)


@router.get("/memory/governance/audit")
async def governance_audit(request: Request) -> dict[str, Any]:
    return {"audit": _system(request).store.rows("audit_events", order="id DESC", limit=200)}


# --- v0.7 adaptive memory endpoints --------------------------------------
def _adaptive(request: Request):
    controller = getattr(_system(request), "adaptive", None)
    if controller is None:
        raise HTTPException(status_code=404, detail="Adaptive memory unavailable")
    return controller


class AdaptiveUtilityRequest(BaseModel):
    memory_id: str
    signals: dict[str, float] = Field(default_factory=dict)


class AdaptiveExperimentRequest(BaseModel):
    policies: list[str] = Field(default_factory=lambda: ["static", "lru", "lfu", "cost_aware", "adaptive"])
    seed: int = 7
    trials: int = 3


class AdaptiveFeedbackRequest(BaseModel):
    task_id: str = ""
    success: bool = True
    latency_ms: float = 0.0
    retrieval_strategy: str = "hybrid"
    prediction_policy: str = "rule"
    retrieval_success: bool = True
    retrieval_latency_ms: float = 0.0
    prefetch_useful: bool = False
    bytes_used: int = 0


class AdaptiveRollbackRequest(BaseModel):
    version: str


@router.get("/adaptive/status")
async def adaptive_status(request: Request) -> dict[str, Any]:
    return _adaptive(request).status()


@router.post("/adaptive/retrieval")
async def adaptive_retrieval(request: Request, body: MultimodalSearchRequest) -> dict[str, Any]:
    selected = _adaptive(request).select_retrieval(body.query)
    return {"query": body.query, "strategy": selected}


@router.post("/adaptive/utility")
async def adaptive_utility(request: Request, body: AdaptiveUtilityRequest) -> dict[str, Any]:
    return _adaptive(request).score(body.memory_id, body.signals)


@router.post("/adaptive/feedback")
async def adaptive_feedback(request: Request, body: AdaptiveFeedbackRequest) -> dict[str, Any]:
    return _adaptive(request).feedback_cycle(**body.model_dump())


@router.post("/adaptive/experiments")
async def adaptive_experiments(request: Request, body: AdaptiveExperimentRequest) -> dict[str, Any]:
    from ..adaptive.experiments import ExperimentEngine

    adaptive = _adaptive(request)
    engine = ExperimentEngine(adaptive.store, adaptive.settings)
    return engine.compare_policies(body.policies, body.seed, body.trials)


@router.get("/adaptive/experiments")
async def adaptive_list_experiments(request: Request) -> dict[str, Any]:
    from ..adaptive.experiments import ExperimentEngine

    adaptive = _adaptive(request)
    return {"experiments": ExperimentEngine(adaptive.store, adaptive.settings).list_experiments()}


@router.get("/adaptive/telemetry")
async def adaptive_telemetry(request: Request, operation: str | None = None) -> dict[str, Any]:
    adaptive = _adaptive(request)
    return {
        "events": adaptive.telemetry.query(operation=operation),
        "stats": adaptive.telemetry.stats(),
    }


@router.get("/adaptive/decisions/{decision_id}")
async def adaptive_decision(decision_id: str, request: Request) -> dict[str, Any]:
    row = _adaptive(request).decisions.get(decision_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Unknown decision: {decision_id}")
    return {**row, "explanation": _adaptive(request).explain(decision_id)}


@router.post("/adaptive/rollback")
async def adaptive_rollback(request: Request, body: AdaptiveRollbackRequest) -> dict[str, Any]:
    return {"rolled_back": _adaptive(request).rollback(body.version)}


@router.get("/adaptive/benchmark")
async def adaptive_benchmark(request: Request) -> dict[str, Any]:
    from ..evaluation.adaptive_benchmark import run_all_adaptive_benchmarks

    adaptive = _adaptive(request)
    return run_all_adaptive_benchmarks(adaptive.settings, adaptive.store)


# --- v0.6 multimodal endpoints -------------------------------------------
def _multimodal(request: Request):
    controller = getattr(_system(request), "multimodal", None)
    if controller is None:
        raise HTTPException(status_code=404, detail="Multimodal memory unavailable")
    return controller


def _public_asset(asset: dict[str, Any]) -> dict[str, Any]:
    data = dict(asset)
    data.pop("storage_location", None)
    return data


class MultimodalSearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=8, ge=1, le=50)


@router.post("/multimodal/ingest")
async def multimodal_ingest(
    request: Request,
    file: UploadFile = File(...),
    media_type: str | None = None,
    duration_hint: float | None = None,
    audio_asset_id: str = "",
) -> dict[str, Any]:
    controller = _multimodal(request)
    data = await file.read()
    try:
        result = controller.ingest(
            data, file.filename or "upload", media_type=media_type,
            duration_hint=duration_hint, audio_asset_id=audio_asset_id,
        )
    except CognitiveMMUError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "asset": _public_asset(result["asset"]),
        "evidence_units": result["evidence_units"],
    }


@router.get("/multimodal/assets")
async def multimodal_assets(request: Request, limit: int = 100) -> dict[str, Any]:
    return {
        "assets": [
            _public_asset(a) for a in _multimodal(request).assets.list_assets(limit=limit)
        ]
    }


@router.get("/multimodal/assets/{asset_id}")
async def multimodal_asset(asset_id: str, request: Request) -> dict[str, Any]:
    asset = _multimodal(request).assets.get_asset(asset_id)
    if asset is None:
        raise HTTPException(status_code=404, detail=f"Unknown asset: {asset_id}")
    return _public_asset(asset.to_dict())


@router.delete("/multimodal/assets/{asset_id}")
async def multimodal_delete_asset(asset_id: str, request: Request) -> dict[str, Any]:
    return {"asset_id": asset_id, "deleted": _multimodal(request).assets.delete_asset(asset_id)}


@router.get("/multimodal/evidence/{evidence_id}")
async def multimodal_evidence(evidence_id: str, request: Request) -> dict[str, Any]:
    row = _multimodal(request).store.get("evidence_units", "evidence_id", evidence_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Unknown evidence: {evidence_id}")
    return row


@router.get("/multimodal/evidence/{evidence_id}/lineage")
async def multimodal_evidence_lineage(evidence_id: str, request: Request) -> dict[str, Any]:
    result = _multimodal(request).lineage(evidence_id)
    if not result:
        raise HTTPException(status_code=404, detail=f"Unknown evidence: {evidence_id}")
    if isinstance(result.get("asset_lineage"), dict):
        asset = result["asset_lineage"].get("asset", {})
        asset.pop("storage_location", None)
    return result


@router.post("/multimodal/search/{kind}")
async def multimodal_search(kind: str, request: Request, body: MultimodalSearchRequest) -> dict[str, Any]:
    controller = _multimodal(request)
    dispatch = {
        "text": controller.retrieval.search_by_text,
        "image": controller.retrieval.search_by_image,
        "audio": controller.retrieval.search_by_audio,
        "video": controller.retrieval.search_by_video,
        "cross-modal": controller.retrieval.search_cross_modal,
    }
    if kind not in dispatch:
        raise HTTPException(status_code=400, detail=f"Unsupported search kind: {kind}")
    results = dispatch[kind](body.query, body.top_k)
    return {"kind": kind, "results": [r.to_dict() for r in results]}


@router.get("/multimodal/graph/{entity_id}")
async def multimodal_graph(entity_id: str, request: Request) -> dict[str, Any]:
    controller = _multimodal(request)
    return {
        "entity_id": entity_id,
        "neighbors": controller.graph.get_cross_modal_neighbors(entity_id),
        "lineage": controller.graph.trace_cross_modal_lineage(entity_id),
    }


@router.get("/multimodal/timeline/{asset_id}")
async def multimodal_timeline(asset_id: str, request: Request) -> dict[str, Any]:
    return {"events": _multimodal(request).timeline(asset_id)}


@router.get("/multimodal/capabilities")
async def multimodal_capabilities(request: Request) -> dict[str, Any]:
    return _multimodal(request).capabilities()


@router.get("/multimodal/statistics")
async def multimodal_statistics(request: Request) -> dict[str, Any]:
    return _multimodal(request).statistics()


@router.get("/multimodal/events")
async def multimodal_events(request: Request, limit: int = 100) -> dict[str, Any]:
    return {"events": _system(request).store.rows("multimodal_events", order="id DESC", limit=limit)}


# --- v0.8 distributed memory endpoints -----------------------------------
def _fabric(request: Request):
    controller = getattr(_system(request), "fabric", None)
    if controller is None:
        raise HTTPException(status_code=404, detail="Distributed memory fabric unavailable")
    return controller


class AgentRegisterRequest(BaseModel):
    agent_id: str
    owner_id: str = ""
    role: str = "worker"
    tenant_id: str = "default"
    capabilities: list[str] = Field(default_factory=list)


class NamespaceRequest(BaseModel):
    namespace_id: str
    owner_agent_id: str
    scope: str = "private_agent"
    tenant_id: str = "default"


class PublishMemoryRequest(BaseModel):
    namespace_id: str
    owner_agent_id: str
    content_reference: str
    semantic_descriptor: str = ""
    confidence: float = 0.0
    provenance: dict[str, Any] = Field(default_factory=dict)


class MemoryOperationRequest(BaseModel):
    operation: str
    memory_id: str
    source_agent_id: str
    destination_scope: str = "team_shared"
    requester_agent_id: str | None = None
    to_agent_id: str | None = None
    content_reference: str = ""
    semantic_descriptor: str = ""
    confidence: float = 0.0
    version: int = 1


class DistributedSearchRequest(BaseModel):
    query: str = Field(min_length=1)
    agent_id: str
    strategy: str | None = None
    top_k: int = Field(default=8, ge=1, le=50)


class ConflictResolveRequestV08(BaseModel):
    conflict_id: str
    policy: str | None = None


class PermissionRequest(BaseModel):
    memory_id: str
    agent_id: str
    permission: str
    granted_by: str


@router.post("/distributed/agents")
async def register_agent(request: Request, body: AgentRegisterRequest) -> dict[str, Any]:
    return _fabric(request).register_agent(body.agent_id, **body.model_dump(exclude={"agent_id"}))


@router.post("/distributed/namespaces")
async def create_namespace(request: Request, body: NamespaceRequest) -> dict[str, Any]:
    return _fabric(request).create_namespace(**body.model_dump())


@router.post("/distributed/memories")
async def publish_memory(request: Request, body: PublishMemoryRequest) -> dict[str, Any]:
    payload = body.model_dump()
    payload["content"] = payload.pop("content_reference")
    return _fabric(request).publish(**payload)


@router.get("/distributed/memories")
async def list_memories(request: Request, namespace_id: str | None = None) -> dict[str, Any]:
    return {"memories": [m.to_dict() for m in _fabric(request).registry.list_memories(namespace_id)]}


@router.post("/distributed/operations")
async def memory_operation(request: Request, body: MemoryOperationRequest) -> dict[str, Any]:
    payload = body.model_dump(
        exclude_none=True,
        exclude={"operation", "memory_id", "source_agent_id"},
    )
    return _fabric(request).exchange(
        body.operation, body.memory_id, body.source_agent_id, **payload
    )


@router.post("/distributed/search")
async def distributed_search(request: Request, body: DistributedSearchRequest) -> dict[str, Any]:
    results = _fabric(request).search(
        body.query, body.agent_id, strategy=body.strategy, top_k=body.top_k
    )
    return {"results": results}


@router.post("/distributed/sync/{memory_id}/{target_agent}")
async def distributed_sync(memory_id: str, target_agent: str, request: Request) -> dict[str, Any]:
    return _fabric(request).sync.sync_memory(memory_id, target_agent)


@router.get("/distributed/status")
async def distributed_status(request: Request) -> dict[str, Any]:
    return _fabric(request).status()


@router.get("/distributed/inspect/{memory_id}")
async def distributed_inspect(memory_id: str, request: Request) -> dict[str, Any]:
    result = _fabric(request).inspect(memory_id)
    if not result:
        raise HTTPException(status_code=404, detail=f"Unknown memory: {memory_id}")
    return result


@router.get("/distributed/conflicts")
async def distributed_conflicts(request: Request) -> dict[str, Any]:
    return {"conflicts": _fabric(request).conflicts.list_conflicts()}


@router.post("/distributed/conflicts/resolve")
async def distributed_resolve(request: Request, body: ConflictResolveRequestV08) -> dict[str, Any]:
    return _fabric(request).conflicts.resolve(body.conflict_id, body.policy)


@router.post("/distributed/permissions")
async def distributed_grant(request: Request, body: PermissionRequest) -> dict[str, Any]:
    ok = _fabric(request).governance.grant(
        body.memory_id, body.agent_id, body.permission, body.granted_by
    )
    return {"granted": ok}


@router.delete("/distributed/permissions/{memory_id}/{agent_id}")
async def distributed_revoke(memory_id: str, agent_id: str, request: Request) -> dict[str, Any]:
    return {"revoked": _fabric(request).governance.revoke(memory_id, agent_id)}


@router.get("/distributed/events")
async def distributed_events(request: Request, limit: int = 100) -> dict[str, Any]:
    return {"events": _fabric(request).events.list(limit=limit)}


@router.post("/distributed/benchmark")
async def distributed_benchmark(request: Request) -> dict[str, Any]:
    from ..evaluation.distributed_benchmark import run_all_distributed_benchmarks

    fabric = _fabric(request)
    return await run_in_threadpool(run_all_distributed_benchmarks, fabric.settings)


# --- v0.9 memory integrity endpoints -------------------------------------
def _integrity(request: Request):
    controller = getattr(_system(request), "integrity", None)
    if controller is None:
        raise HTTPException(status_code=404, detail="Memory integrity subsystem unavailable")
    return controller


class RegisterMemoryRequest(BaseModel):
    memory_id: str
    content_preview: str
    source_id: str = ""
    source_agent_id: str = ""
    confidence: float = 0.0
    evidence_refs: list[str] = Field(default_factory=list)
    temporal_validity: dict[str, Any] = Field(default_factory=dict)
    namespace_id: str = ""


class AddEvidenceRequest(BaseModel):
    evidence_id: str
    memory_id: str
    content_preview: str
    source_id: str = ""
    trust_level: str = "SOURCE_UNVERIFIED"
    valid_until: str = ""


class VerifyRequest(BaseModel):
    memory_id: str
    verified_by: str = "system"


class DriftRequest(BaseModel):
    memory_id: str
    new_claim: str
    source_id: str = ""


class TrustRetrieveRequest(BaseModel):
    query: str = Field(min_length=1)
    policy: str | None = None


class QuarantineRequest(BaseModel):
    memory_id: str
    reason: str
    actor: str = "system"


class RestoreRequest(BaseModel):
    memory_id: str
    state: str = "VERIFIED"
    actor: str = "system"


@router.post("/integrity/memories")
async def integrity_register(request: Request, body: RegisterMemoryRequest) -> dict[str, Any]:
    return _integrity(request).register_memory(**body.model_dump()).to_dict()


@router.get("/integrity/memories")
async def integrity_list(request: Request) -> dict[str, Any]:
    return {"memories": _system(request).store.rows("integrity_memories", limit=200)}


@router.post("/integrity/evidence")
async def integrity_evidence(request: Request, body: AddEvidenceRequest) -> dict[str, Any]:
    payload = body.model_dump()
    payload.pop("memory_id")
    return _integrity(request).add_evidence(body.memory_id, **payload)


@router.post("/integrity/verify")
async def integrity_verify(request: Request, body: VerifyRequest) -> dict[str, Any]:
    return _integrity(request).verify(body.memory_id, body.verified_by)


@router.post("/integrity/drift")
async def integrity_drift(request: Request, body: DriftRequest) -> dict[str, Any]:
    return _integrity(request).detect_drift(body.memory_id, body.new_claim, body.source_id)


@router.post("/integrity/retrieve")
async def integrity_retrieve(request: Request, body: TrustRetrieveRequest) -> dict[str, Any]:
    return {"results": _integrity(request).retrieve(body.query, body.policy)}


@router.post("/integrity/revalidate")
async def integrity_revalidate(request: Request, memory_id: str) -> dict[str, Any]:
    return {"scheduled": _integrity(request).schedule_revalidation(memory_id)}


@router.post("/integrity/process-due")
async def integrity_process_due(request: Request) -> dict[str, Any]:
    return {"results": _integrity(request).process_due()}


@router.post("/integrity/quarantine")
async def integrity_quarantine(request: Request, body: QuarantineRequest) -> dict[str, Any]:
    return {"quarantined": _integrity(request).quarantine(
        body.memory_id, body.reason, actor=body.actor
    )}


@router.post("/integrity/restore")
async def integrity_restore(request: Request, body: RestoreRequest) -> dict[str, Any]:
    return {"restored": _integrity(request).restore(
        body.memory_id, body.state, body.actor
    )}


@router.get("/integrity/inspect/{memory_id}")
async def integrity_inspect(memory_id: str, request: Request) -> dict[str, Any]:
    result = _integrity(request).inspector.inspect(memory_id)
    if not result:
        raise HTTPException(status_code=404, detail=f"Unknown memory: {memory_id}")
    return result


@router.get("/integrity/status")
async def integrity_status(request: Request) -> dict[str, Any]:
    return _integrity(request).status()


@router.get("/integrity/events")
async def integrity_events(request: Request, limit: int = 100) -> dict[str, Any]:
    return {"events": _integrity(request).telemetry.list(limit=limit)}


@router.post("/integrity/benchmark")
async def integrity_benchmark(request: Request) -> dict[str, Any]:
    from ..evaluation.integrity_benchmark import run_all_integrity_benchmarks

    return await run_in_threadpool(
        run_all_integrity_benchmarks, _integrity(request).settings
    )


# --- v1.0 stable runtime endpoints ---------------------------------------
async def _runtime(request: Request):
    from ..runtime.config import RuntimeConfig
    from ..runtime.runtime import CognitiveRuntime

    app = request.app
    runtime = getattr(app.state, "runtime", None)
    if runtime is None:
        system = _system(request)
        runtime = CognitiveRuntime(RuntimeConfig.from_settings(system.settings))
        await runtime.initialize()
        app.state.runtime = runtime
    return runtime


class RuntimeStoreRequest(BaseModel):
    content: str
    namespace: str = "default"
    descriptor: str = ""
    memory_type: str = "SEMANTIC"
    agent_id: str = ""
    confidence: float = 0.0


class RuntimeRetrieveRequest(BaseModel):
    query: str = Field(min_length=1)
    namespace: str | None = None
    top_k: int | None = None
    policy: str | None = None


@router.get("/runtime/status")
async def runtime_status(request: Request) -> dict[str, Any]:
    return await (await _runtime(request)).status()


@router.post("/runtime/memory")
async def runtime_store(request: Request, body: RuntimeStoreRequest) -> dict[str, Any]:
    return await (await _runtime(request)).memory.store(**body.model_dump())


@router.get("/runtime/memory")
async def runtime_list(request: Request, namespace: str | None = None) -> dict[str, Any]:
    runtime = await _runtime(request)
    return {"memories": await runtime.memory.list(namespace)}


@router.post("/runtime/retrieve")
async def runtime_retrieve(request: Request, body: RuntimeRetrieveRequest) -> dict[str, Any]:
    results = await (await _runtime(request)).memory.retrieve(**body.model_dump())
    return {"results": results}


@router.post("/runtime/verify")
async def runtime_verify(request: Request, memory_id: str) -> dict[str, Any]:
    return await (await _runtime(request)).verify(memory_id)


@router.get("/runtime/inspect/{memory_id}")
async def runtime_inspect(memory_id: str, request: Request) -> dict[str, Any]:
    result = await (await _runtime(request)).inspect(memory_id)
    if not result.get("unified") and not result.get("integrity"):
        raise HTTPException(status_code=404, detail=f"Unknown memory: {memory_id}")
    return result


@router.post("/runtime/migrate")
async def runtime_migrate(request: Request) -> dict[str, Any]:
    return {"migrated": await (await _runtime(request)).migrate()}


@router.post("/runtime/benchmark")
async def runtime_benchmark(request: Request) -> dict[str, Any]:
    from ..runtime.benchmark import run_release_benchmark

    return await run_in_threadpool(run_release_benchmark)


@router.get("/inspector", response_class=HTMLResponse)
async def inspector() -> str:
    from .inspector import INSPECTOR_HTML

    return INSPECTOR_HTML


def create_app(system: CognitiveMMUSystem) -> FastAPI:
    app = FastAPI(title="Cognitive MMU v0.4", version="0.4.0")
    app.state.system = system
    app.include_router(router)

    @app.on_event("shutdown")
    async def _shutdown_runtime() -> None:
        runtime = getattr(app.state, "runtime", None)
        if runtime is not None:
            await runtime.shutdown()

    return app
