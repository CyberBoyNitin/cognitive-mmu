from __future__ import annotations

import json
from dataclasses import replace

import pytest

from app.core.config import Settings
from app.cognitive.controller import CognitiveMemoryController
from app.evaluation.memory_benchmark import run_all_memory_benchmarks
from app.memory_lifecycle.store import LifecycleStore


def test_retrieval_respects_evidence_scope_and_lifecycle(tmp_path) -> None:
    settings = replace(Settings(), db_path=tmp_path / "c.db")
    store = LifecycleStore(settings.db_path)
    controller = CognitiveMemoryController(store, settings)
    controller.bind_session("S", "T")
    verified = controller.semantic.create_fact(
        "Alpha", "uses", "PostgreSQL", evidence_status="SOURCE_VERIFIED",
        source_type="SOURCE_VERIFIED", supporting_document_ids=["DOC_1"],
        scope="project_shared",
    )
    weak = controller.semantic.create_fact(
        "Alpha", "uses", "MySQL", evidence_status="SOURCE_UNVERIFIED",
        source_type="MODEL_INFERRED", scope="user_private",
    )
    results = controller.retrieve_memory("PostgreSQL", scope="project_shared")
    assert any(r["memory_id"] == verified.fact_id for r in results)
    assert all(r["memory_id"] != weak.fact_id for r in results)
    assert all("ranking_signals" in r and "reason" in r for r in results)
    controller.forget_memory(weak.fact_id, "delete")
    assert not any(r["memory_id"] == weak.fact_id for r in controller.retrieve_memory("MySQL"))
    fused = controller.retrieval.retrieve_with_provenance("PostgreSQL")
    assert fused and all("ranking_signals" in r for r in fused)
    assert any("entity" in r["ranking_signals"] for r in fused)
    store.close()


def test_memory_benchmarks_are_measured_and_serializable() -> None:
    result = run_all_memory_benchmarks(Settings())
    json.dumps(result)
    names = {s["scenario"] for s in result["scenarios"]}
    assert names == {
        "A_longmem", "B_locomo", "C_memoryagentbench", "D_consolidation_quality",
        "E_contradiction", "F_poisoning", "G_selective_forgetting",
        "H_procedural_learning", "I_consolidation_cost", "J_llm_consolidation",
    }
    poisoning = next(s for s in result["scenarios"] if s["scenario"] == "F_poisoning")
    assert poisoning["trusted_facts"] == 0
    assert poisoning["unauthorized_share"] is False
    forgetting = next(s for s in result["scenarios"] if s["scenario"] == "G_selective_forgetting")
    assert forgetting["deleted"] and forgetting["dependents_marked"]
    assert forgetting["hidden_index_results"] == 0
    cost = next(s for s in result["scenarios"] if s["scenario"] == "I_consolidation_cost")
    assert len(cost["modes"]) == 5
    llm = next(s for s in result["scenarios"] if s["scenario"] == "J_llm_consolidation")
    assert llm["proposer_available"] is True
    assert llm["llm_proposals"] >= 1
    assert llm["prompt_tokens"] > 0
    for public in ("A_longmem", "B_locomo", "C_memoryagentbench"):
        row = next(s for s in result["scenarios"] if s["scenario"] == public)
        assert row.get("dataset") not in {None, "synthetic_fallback"}
    assert "report_markdown" in result
