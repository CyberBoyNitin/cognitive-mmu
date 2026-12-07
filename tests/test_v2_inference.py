from __future__ import annotations

import asyncio

from app.inference.attention_observer import AttentionObserver
from app.inference.inference_loop import InferenceLoop
from app.inference.mock_model import MockModel
from app.system import CognitiveMMUSystem

from conftest import long_text


def _pages(system: CognitiveMMUSystem, count: int = 2) -> list[str]:
    return [
        system.manager.allocate_page(
            long_text(25, prefix=f"v2_{index}"), source_name=f"v2_{index}.txt"
        ).pages[0].page_id
        for index in range(count)
    ]


def test_backward_compatible_explicit_page_fault(system: CognitiveMMUSystem) -> None:
    ids = _pages(system)
    model = MockModel.from_fetch_plan([ids[1]], "Answer from second page")
    result = asyncio.run(
        InferenceLoop(system.manager, model, system.settings).run(
            "Compare the two pages", prefetch=False
        )
    )
    assert result.success
    assert "[[" not in result.answer
    assert any(f["page_id"] == ids[1] for f in result.page_faults)


def test_memory_search_control_token(system: CognitiveMMUSystem) -> None:
    ids = _pages(system)
    model = MockModel(
        responses=[
            "[[SEARCH_MEMORY:v2_0 alpha]]",
            f"[[FETCH_PAGE:{ids[0]}]]",
            "final answer",
        ]
    )
    result = asyncio.run(
        InferenceLoop(system.manager, model, system.settings).run(
            "Find the relevant page", prefetch=False
        )
    )
    assert result.success
    assert len(result.search_events) == 1
    assert result.search_events[0]["query"] == "v2_0 alpha"
    assert ids[0] in system.manager.active
    assert "final answer" in result.answer


def test_predictive_paging_without_attention(settings) -> None:
    from dataclasses import replace

    predictive = replace(settings, prefetch_mode="conservative")
    system = CognitiveMMUSystem.create(predictive)
    try:
        _pages(system, 1)
        model = MockModel(responses=["final answer"])
        result = asyncio.run(
            InferenceLoop(system.manager, model, system.settings).run(
                "Explain v2_0 alpha topic"
            )
        )
        assert result.success
        assert result.memory_state["attention"]["attention_available"] is False
        assert result.predictions  # predictions generated without any attention backend
    finally:
        system.close()


def test_attention_unavailable_fallback(system: CognitiveMMUSystem) -> None:
    observer = AttentionObserver(system.settings, adapter=None, enabled=True)
    assert observer.capabilities().attention_available is False
    assert observer.observe([{"role": "user", "content": "x"}]) == []
    ids = _pages(system, 1)
    model = MockModel.from_fetch_plan([ids[0]], "done")
    result = asyncio.run(
        InferenceLoop(
            system.manager, model, system.settings, attention_observer=observer
        ).run("task", prefetch=False)
    )
    assert result.success
    assert observer.stats()["signals_recorded"] == 0


def test_safe_boundaries_budget_and_no_race(settings) -> None:
    from dataclasses import replace

    predictive = replace(settings, prefetch_mode="aggressive")
    system = CognitiveMMUSystem.create(predictive)
    try:
        _pages(system, 3)
        model = MockModel(responses=["answer 1", "answer 2"])
        loop = InferenceLoop(system.manager, model, system.settings)
        first = asyncio.run(loop.run("Explain v2_0 alpha v2_1 beta"))
        second = asyncio.run(loop.run("Explain v2_2 alpha"))
        assert first.success and second.success
        assert all(t <= system.settings.max_l1_tokens for t in first.context_tokens + second.context_tokens)
        assert system.manager.last_context.total_tokens <= system.settings.max_l1_tokens
        assert system.manager.prefetcher.get_prefetch_statistics()["queue_size"] == 0
        assert first.context_allocation["total"] <= first.context_allocation["budget"]
    finally:
        system.close()
