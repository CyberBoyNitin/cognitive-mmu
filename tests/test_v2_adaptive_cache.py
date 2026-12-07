from __future__ import annotations

import pytest

from app.core.exceptions import MemoryCapacityError
from app.system import CognitiveMMUSystem


def _page(system: CognitiveMMUSystem, token: str = "topic"):
    return system.manager.allocate_page(
        f"{token} alpha beta gamma delta\n" * 30, source_name=f"{token}.txt"
    ).pages[0]


def test_admission_and_value_components(system: CognitiveMMUSystem) -> None:
    page = _page(system, "admission")
    decision = system.manager.adaptive.admit_page(
        page, tier="warm", query="admission alpha"
    )
    assert decision.admitted
    assert decision.tier in {"probationary", "protected"}
    assert set(decision.components) >= {
        "recency", "frequency", "relevance", "usefulness", "importance"
    }
    value, components = system.manager.adaptive.calculate_cache_value(page, "admission")
    assert 0.0 <= value <= 1.0 and components["relevance"] > 0


def test_promotion_demotion_and_release(system: CognitiveMMUSystem) -> None:
    page = _page(system, "tiers")
    adaptive = system.manager.adaptive
    adaptive.admit_page(page, tier="speculative", prediction_score=0.9)
    assert page.page_id in adaptive.speculative_pages
    adaptive.promote_page(page.page_id)
    assert page.page_id in adaptive.protected_pages
    assert page.page_id not in adaptive.speculative_pages
    adaptive.demote_page(page.page_id)
    assert page.page_id in adaptive.probationary_pages
    adaptive.release_page(page.page_id, "test")
    assert page.page_id not in adaptive.probationary_pages


def test_pin_and_lease_block_eviction(system: CognitiveMMUSystem) -> None:
    first = _page(system, "pinned")
    second = _page(system, "leased")
    system.manager.fetch_page(first.page_id)
    system.manager.fetch_page(second.page_id)
    system.manager.pin_page(first.page_id)
    with pytest.raises(MemoryCapacityError):
        system.manager.evict_page(first.page_id)
    system.manager.lease_page(second.page_id, "task-1")
    with pytest.raises(MemoryCapacityError):
        system.manager.evict_page(second.page_id)
    assert first.page_id in system.manager.active
    assert second.page_id in system.manager.active


def test_speculative_page_can_be_released(system: CognitiveMMUSystem) -> None:
    page = _page(system, "spec")
    system.manager.prefetch_into_l2(
        page.page_id, {"reason": "prefetch", "prediction_score": 0.95}
    )
    assert page.page_id in system.manager.speculative
    assert system.manager.get_page_lifecycle(page.page_id) == "PREFETCHED"
    assert system.manager.release_speculative(page.page_id)
    assert system.manager.get_page_lifecycle(page.page_id) == "COLD"
    assert system.manager.get_page(page.page_id).raw_text == page.raw_text


def test_thrashing_detection_and_cooldown(system: CognitiveMMUSystem) -> None:
    adaptive = system.manager.adaptive
    for _ in range(system.settings.thrashing_cycle_threshold):
        adaptive.record_eviction("PAGE_000001")
    assert adaptive.get_cache_statistics()["thrashing_events"] >= 1
    assert adaptive.is_thrashing()
    page = _page(system, "cool")
    decision = adaptive.admit_page(page, tier="speculative", prediction_score=0.9)
    assert decision.admitted is False
    assert "thrashing" in decision.reason
