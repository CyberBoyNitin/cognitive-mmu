from __future__ import annotations

import asyncio
from dataclasses import replace

from app.inference.inference_loop import InferenceLoop
from app.inference.mock_model import MockModel
from app.system import CognitiveMMUSystem

from conftest import long_text


def _ingest(system: CognitiveMMUSystem, count: int) -> list[str]:
    ids = []
    for index in range(count):
        result = system.manager.allocate_page(
            long_text(40, prefix=f"clue_{index}"), source_name=f"clue_{index}.txt"
        )
        ids.append(result.pages[0].page_id)
    return ids


def test_explicit_page_fault_is_intercepted_and_loaded(system: CognitiveMMUSystem) -> None:
    ids = _ingest(system, 2)
    model = MockModel.from_fetch_plan([ids[1]], f"Answer from {ids[1]}")
    result = asyncio.run(InferenceLoop(system.manager, model, system.settings).run("Compare clues"))
    assert result.success
    assert "[[FETCH_PAGE" not in result.answer
    assert result.page_faults[0]["status"] == "loaded"
    assert ids[1] in system.manager.active
    assert system.manager.get_events("page_fault")


def test_invalid_and_missing_page_ids(system: CognitiveMMUSystem) -> None:
    system.manager.allocate_page(long_text(30), source_name="a.txt")
    model = MockModel(responses=["[[FETCH_PAGE:BOGUS]]", "[[FETCH_PAGE:PAGE_999999]]", "done"])
    result = asyncio.run(InferenceLoop(system.manager, model, system.settings).run("task"))
    assert "done" in result.answer
    statuses = [event["status"] for event in result.fault_events]
    assert "invalid_page_id" in statuses
    assert "page_not_found" in statuses


def test_duplicate_fetches_are_rejected(system: CognitiveMMUSystem) -> None:
    ids = _ingest(system, 1)
    model = MockModel(responses=[f"[[FETCH_PAGE:{ids[0]}]]"] * 4 + ["done"])
    result = asyncio.run(InferenceLoop(system.manager, model, system.settings).run("task"))
    assert "done" in result.answer
    assert any(e["status"] == "duplicate_fetch_rejected" for e in result.fault_events)


def test_page_fault_limit_prevents_infinite_loops(settings) -> None:
    limited = replace(settings, max_page_faults=2, max_inference_rounds=8)
    system = CognitiveMMUSystem.create(limited)
    try:
        ids = _ingest(system, 6)
        model = MockModel(responses=[f"[[FETCH_PAGE:{pid}]]" for pid in ids])
        result = asyncio.run(InferenceLoop(system.manager, model, system.settings).run("task"))
        assert result.stop_reason == "page_fault_limit"
        assert len(result.page_faults) == 2
        assert not result.success
    finally:
        system.close()


def test_malformed_control_sequence_does_not_crash(system: CognitiveMMUSystem) -> None:
    ids = _ingest(system, 1)
    model = MockModel(responses=["[[FETCH_PAGE:PARTIAL", f"[[FETCH_PAGE:{ids[0]}]]", "final"])
    result = asyncio.run(InferenceLoop(system.manager, model, system.settings).run("task"))
    assert result.success
    assert any(e["status"] == "malformed_control_sequence" for e in result.fault_events)


def test_fault_under_pressure_evicts_and_preserves_source(settings) -> None:
    small = replace(settings, max_active_page_slots=2)
    system = CognitiveMMUSystem.create(small)
    try:
        ids = _ingest(system, 3)
        for pid in ids[:2]:
            assert system.manager.fetch_page(pid).status == "loaded"
        third = system.manager.fetch_page(ids[2])
        assert third.status == "loaded"
        assert third.evicted_page_id is not None
        assert system.manager.get_page(third.evicted_page_id) is not None
        assert ids[2] in system.manager.active
    finally:
        system.close()
