from __future__ import annotations

from app.core.exceptions import MemoryCapacityError
from app.memory.eviction import SemanticEvictionEngine
from app.memory.page import Page
from app.system import CognitiveMMUSystem

from conftest import long_text


def _load_pages(system: CognitiveMMUSystem, count: int) -> list[str]:
    ids: list[str] = []
    for index in range(count):
        result = system.manager.allocate_page(
            long_text(45, prefix=f"topic_{index}"), source_name=f"doc_{index}.txt"
        )
        fault = system.manager.fetch_page(result.pages[0].page_id)
        assert fault.status == "loaded"
        ids.append(result.pages[0].page_id)
    return ids


def test_pinned_pages_are_never_evicted(system: CognitiveMMUSystem) -> None:
    ids = _load_pages(system, system.settings.max_active_page_slots)
    pinned = ids[0]
    system.manager.pin_page(pinned)
    for _ in range(10):
        system.manager.evict_page()
    assert pinned in system.manager.active
    assert system.manager.page_table.get_residency(pinned) == "L1"

    try:
        system.manager.evict_page(pinned)
    except MemoryCapacityError:
        pass
    else:
        raise AssertionError("pinned page should not be directly evictable")


def test_unpinned_pages_can_be_evicted_and_logged(system: CognitiveMMUSystem) -> None:
    ids = _load_pages(system, 2)
    assert system.manager.evict_page(ids[0])
    assert ids[0] not in system.manager.active
    assert system.manager.page_table.get_residency(ids[0]) == "L2"
    event = system.manager.eviction.events[-1]
    assert event.page_id == ids[0]
    assert event.previous_residency == "L1"
    assert event.reason == "manual"
    assert event.timestamp
    assert set(event.score_components) == {"recency", "frequency", "relevance", "importance"}
    assert system.manager.get_events("eviction")


def test_eviction_excludes_dependencies_and_uses_deterministic_ties(
    system: CognitiveMMUSystem,
) -> None:
    engine: SemanticEvictionEngine = system.manager.eviction
    timestamp = "2026-01-01T00:00:00+00:00"
    pages = [
        Page(
            page_id=f"PAGE_{i:06d}", virtual_address=f"VA_{i:06d}",
            document_id="DOC_000001", page_index=i, raw_text="same",
            descriptor="same descriptor", token_count=2,
            last_accessed=timestamp,
        )
        for i in range(3)
    ]
    decision = engine.select_victim(pages, query="", dependencies={pages[0].page_id})
    assert decision is not None and decision.page_id == pages[1].page_id
    engine.select_victim(pages, protected_ids={pages[1].page_id})
    decision = engine.select_victim(pages)
    assert decision is not None and decision.page_id == pages[0].page_id
