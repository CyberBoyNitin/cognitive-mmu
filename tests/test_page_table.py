from __future__ import annotations

from app.system import CognitiveMMUSystem


def _pages(system: CognitiveMMUSystem, count: int = 5):
    return system.manager.allocate_page(
        "\n".join(
            f"document section {i}: authentication tokens database pooling"
            for i in range(320)
        ),
        source_name="table.txt",
    ).pages[:count]


def test_page_table_maps_virtual_addresses(system: CognitiveMMUSystem) -> None:
    pages = _pages(system)
    for page in pages:
        entry = system.manager.page_table.get_page(page.page_id)
        assert entry is not None
        assert entry.virtual_address == page.virtual_address
        assert system.manager.page_table.get_by_virtual_address(page.virtual_address) == entry
        assert system.manager.page_table.get_residency(page.page_id) == "L3"


def test_page_table_mutations(system: CognitiveMMUSystem) -> None:
    page = _pages(system, 1)[0]
    table = system.manager.page_table
    assert table.update_descriptor(page.page_id, "new compact descriptor")
    assert table.get_page(page.page_id).descriptor == "new compact descriptor"
    table.mark_accessed(page.page_id)
    assert table.get_page(page.page_id).access_count == 1
    table.set_residency(page.page_id, "L1")
    assert table.get_residency(page.page_id) == "L1"
    assert table.remove_page(page.page_id)
    assert table.get_page(page.page_id) is None
    assert table.get_by_virtual_address(page.virtual_address) is None


def test_descriptor_search_and_compact_render(system: CognitiveMMUSystem) -> None:
    pages = _pages(system, 5)
    table = system.manager.page_table
    hits = table.search_descriptors("authentication")
    assert hits and hits[0][1] > 0
    text, tokens, included = table.render(query="authentication", max_tokens=90)
    assert tokens <= 90
    assert len(included) < len(pages)
    assert "omitted" in text
    page_ids = {p.page_id for p in pages}
    assert set(included) <= page_ids
    assert all(pid in text for pid in included)
