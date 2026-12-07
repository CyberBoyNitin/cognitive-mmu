"""FastAPI surface. Bind to 127.0.0.1 by default (see app.main serve)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, File, HTTPException, Request, UploadFile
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


def create_app(system: CognitiveMMUSystem) -> FastAPI:
    app = FastAPI(title="Cognitive MMU v0.1", version="0.1.0")
    app.state.system = system
    app.include_router(router)
    return app
