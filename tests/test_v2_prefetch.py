from __future__ import annotations

import asyncio

from app.memory.predictive_paging import Prediction
from app.memory.prefetcher import PrefetchRequest
from app.system import CognitiveMMUSystem

from conftest import long_text


def _prediction(page_id: str, score: float, task_id: str = "task-1") -> Prediction:
    return Prediction(
        prediction_id="PRD_TEST", session_id="session-1", task_id=task_id,
        page_id=page_id, prediction_score=score, confidence=score,
        contributing_signals={"task": score}, reason="test",
    )


def _page(system: CognitiveMMUSystem, token: str):
    return system.manager.allocate_page(
        long_text(30, prefix=token), source_name=f"{token}.txt"
    ).pages[0]


def test_high_confidence_prefetch_loads_l2(system: CognitiveMMUSystem) -> None:
    page = _page(system, "prefetch")
    prefetcher = system.manager.prefetcher

    async def scenario() -> None:
        count = await prefetcher.schedule_prefetch(
            [_prediction(page.page_id, 0.80)], "task-1", "session-1"
        )
        assert count == 1
        await prefetcher.drain()

    asyncio.run(scenario())
    assert page.page_id in system.manager.speculative
    assert system.manager.get_page_lifecycle(page.page_id) == "PREFETCHED"
    assert page.page_id not in system.manager.active
    assert prefetcher.get_prefetch_statistics()["completed"] >= 1


def test_low_confidence_candidate_rejected(system: CognitiveMMUSystem) -> None:
    page = _page(system, "lowconf")

    async def scenario() -> None:
        count = await system.manager.prefetcher.schedule_prefetch(
            [_prediction(page.page_id, 0.10)], "task-1", "session-1"
        )
        assert count == 0
        await system.manager.prefetcher.drain()

    asyncio.run(scenario())
    assert page.page_id not in system.manager.speculative


def test_duplicate_and_capacity_limits(system: CognitiveMMUSystem) -> None:
    first = _page(system, "one")
    second = _page(system, "two")
    system.manager.prefetcher.settings.max_prefetch_pages = 1

    async def scenario() -> None:
        scheduled = await system.manager.prefetcher.schedule_prefetch(
            [_prediction(first.page_id, 0.8), _prediction(second.page_id, 0.8)],
            "task-1", "session-1",
        )
        assert scheduled == 1
        again = await system.manager.prefetcher.schedule_prefetch(
            [_prediction(first.page_id, 0.8)], "task-1", "session-1"
        )
        assert again == 0
        await system.manager.prefetcher.drain()

    asyncio.run(scenario())
    assert len(system.manager.speculative) == 1
    assert system.manager.prefetcher.stats["duplicates"] >= 1


def test_demand_page_wins_over_speculation(system: CognitiveMMUSystem) -> None:
    demanded = _page(system, "demand")
    speculative = _page(system, "spec")

    async def scenario() -> None:
        await system.manager.prefetcher.schedule_prefetch(
            [_prediction(speculative.page_id, 0.80)], "task-1", "session-1"
        )
        await system.manager.prefetcher.drain()

    asyncio.run(scenario())
    result = system.manager.fetch_page(demanded.page_id, query="demand")
    assert result.status == "loaded"
    assert demanded.page_id in system.manager.active
    assert speculative.page_id in system.manager.speculative


def test_failed_prefetch_does_not_break_demand(system: CognitiveMMUSystem) -> None:
    page = _page(system, "recover")

    async def scenario() -> None:
        request = PrefetchRequest(
            "PAGE_999999", _prediction("PAGE_999999", 0.95), "task-1", "session-1"
        )
        status = await system.manager.prefetcher.prefetch_page(request)
        assert status == "missing"
        await system.manager.prefetcher.drain()

    asyncio.run(scenario())
    assert system.manager.fetch_page(page.page_id).status == "loaded"


def test_speculation_cancellation(system: CognitiveMMUSystem) -> None:
    page = _page(system, "cancel")
    prefetcher = system.manager.prefetcher

    async def scenario() -> None:
        await prefetcher.schedule_prefetch(
            [_prediction(page.page_id, 0.80, task_id="old-task")],
            "old-task", "session-1",
        )
        cancelled = prefetcher.cancel_prefetch(task_id="old-task")
        assert cancelled >= 1
        await prefetcher.drain()

    asyncio.run(scenario())
    assert page.page_id not in system.manager.speculative
    assert prefetcher.stats["cancelled"] >= 1
