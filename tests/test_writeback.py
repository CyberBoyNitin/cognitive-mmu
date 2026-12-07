from __future__ import annotations

import pytest

from app.system import CognitiveMMUSystem

from conftest import long_text


def test_writeback_preserves_source_content(system: CognitiveMMUSystem) -> None:
    result = system.manager.allocate_page(long_text(40), source_name="source.txt")
    page_id = result.pages[0].page_id
    original = system.manager.get_page(page_id).raw_text

    record = system.manager.writeback_page(
        page_id,
        conclusion="Derived insight: the source describes topic patterns.",
        status="model_generated",
        update_descriptor="derived topic patterns insight",
        metadata={"experiment": "test"},
    )
    after = system.manager.get_page(page_id)
    assert after.raw_text == original
    assert after.is_dirty
    assert record["raw_text_unchanged"] is True
    assert record["status"] == "model_generated"
    assert record["source_page_ids"] == [page_id]
    assert system.manager.page_table.get_page(page_id).descriptor == "derived topic patterns insight"


def test_derived_memory_retains_sources_and_history(system: CognitiveMMUSystem) -> None:
    result = system.manager.allocate_page(long_text(40), source_name="a.txt")
    other = system.manager.allocate_page(long_text(40), source_name="b.txt")
    first = result.pages[0].page_id
    second = other.pages[0].page_id
    system.manager.writeback_page(
        first, "Cross-page conclusion", status="verified", source_page_ids=[second]
    )
    memories = system.manager.writeback.get_derived_memories(first)
    assert memories and memories[0]["source_page_ids"] == [first, second]
    assert memories[0]["status"] == "verified"
    assert system.manager.writeback.get_page_history(first) == []
    system.manager.writeback.writeback_page(
        first, "Updated conclusion", update_descriptor="updated derived descriptor"
    )
    history = system.manager.writeback.get_page_history(first)
    assert history and history[0]["descriptor"] == "updated derived descriptor"
    assert system.manager.get_page(first).raw_text == result.pages[0].raw_text


def test_invalid_derived_memory_is_rejected(system: CognitiveMMUSystem) -> None:
    with pytest.raises(ValueError):
        system.manager.writeback_page("PAGE_999999", "no such page")
    with pytest.raises(ValueError):
        system.manager.writeback.save_derived_memory([], "no sources")
