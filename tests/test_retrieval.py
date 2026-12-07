from __future__ import annotations

from app.memory.retrieval import BM25Index, EmbeddingProvider, RetrievalEngine
from app.system import CognitiveMMUSystem


def _corpus(system: CognitiveMMUSystem):
    result = system.manager.allocate_page(
        "JWT authentication middleware validates bearer tokens and checks expiry.\n" * 12,
        source_name="auth.txt",
    )
    system.manager.allocate_page(
        "Database connection pooling reuses open connections across requests.\n" * 12,
        source_name="db.txt",
    )
    return result


def test_lexical_retrieval_without_embeddings(system: CognitiveMMUSystem) -> None:
    _corpus(system)
    engine: RetrievalEngine = system.manager.retrieval
    results = engine.search_pages("JWT authentication token validation", top_k=2)
    assert results
    assert results[0].page_id.startswith("PAGE_")
    assert results[0].method == "lexical_bm25"
    assert results[0].residency in {"L1", "L2", "L3"}
    assert results[0].descriptor and results[0].score > 0
    assert engine.info()["embeddings_enabled"] is False


def test_descriptor_and_document_search(system: CognitiveMMUSystem) -> None:
    first = _corpus(system)
    engine = system.manager.retrieval
    assert engine.search_by_descriptor("database pooling")
    assert engine.search_by_document(first.document_id)
    assert engine.retrieve_relevant_pages("connection pooling")


def test_missing_embedding_model_degrades_gracefully(system: CognitiveMMUSystem) -> None:
    provider = EmbeddingProvider("definitely-not-a-real-model-name")
    assert provider.available is False
    engine = RetrievalEngine(
        system.store, system.manager.page_table,
        embedding_enabled=True, embedding_model="definitely-not-a-real-model-name",
    )
    _corpus(system)
    engine.invalidate()
    results = engine.search_pages("JWT token")
    assert results and results[0].method == "lexical_bm25"


def test_bm25_scores_relevant_document_higher() -> None:
    index = BM25Index()
    from app.memory.page import Page

    pages = [
        Page("PAGE_000001", "VA_000001", "DOC_1", 0, "jwt token auth", "jwt auth", 4),
        Page("PAGE_000002", "VA_000002", "DOC_2", 0, "database pool", "database", 3),
    ]
    index.build(pages)
    assert index.score("jwt auth", "PAGE_000001") > index.score("jwt auth", "PAGE_000002")
