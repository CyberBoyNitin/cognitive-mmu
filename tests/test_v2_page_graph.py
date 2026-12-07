from __future__ import annotations

import pytest

from app.system import CognitiveMMUSystem


def _pages(system: CognitiveMMUSystem) -> list[str]:
    ids = []
    for token in ("alpha", "beta", "gamma"):
        ids.append(
            system.manager.allocate_page(
                f"Module {token} references shared entity SHARED_ENTITY_9.\n" * 8,
                source_name=f"{token}.py",
                metadata={"role": token},
            ).pages[0].page_id
        )
    return ids


def test_valid_relationship_insertion_and_provenance(system: CognitiveMMUSystem) -> None:
    first, second, _ = _pages(system)
    edge = system.manager.page_graph.add_relationship(
        first, second, "DEPENDS_ON", 0.85,
        evidence="shared entity SHARED_ENTITY_9",
        origin="entity_extraction", verified=False,
    )
    assert edge.score == 0.85 and edge.verified is False
    related = system.manager.page_graph.get_related_pages(first, relation_type="DEPENDS_ON")
    assert related and related[0].target_page_id == second
    assert related[0].evidence == "shared entity SHARED_ENTITY_9"
    assert system.manager.page_graph.get_page_neighbors(first) == [second]
    stats = system.manager.get_graph_statistics()
    assert stats["edges"] >= 1 and stats["unverified_edges"] >= 1


def test_invalid_relationships_are_rejected(system: CognitiveMMUSystem) -> None:
    first, second, _ = _pages(system)
    graph = system.manager.page_graph
    with pytest.raises(ValueError):
        graph.add_relationship(first, second, "NOT_A_RELATION", 0.5)
    with pytest.raises(ValueError):
        graph.add_relationship(first, first, "SAME_ENTITY", 0.5)
    with pytest.raises(ValueError):
        graph.add_relationship(first, second, "RELATED_TOPIC", 1.5)
    with pytest.raises(ValueError):
        graph.add_relationship(first, "PAGE_999999", "RELATED_TOPIC", 0.5)
    assert graph.remove_relationship(first, second, "DEPENDS_ON") == 0


def test_graph_expansion_and_lineage(system: CognitiveMMUSystem) -> None:
    first, second, _ = _pages(system)
    system.manager.page_graph.add_relationship(
        first, second, "RELATED_TOPIC", 0.9, evidence="manual", origin="explicit_metadata"
    )
    results = system.manager.hybrid.retrieve_with_graph_expansion(
        "alpha", [first], top_k=5
    )
    assert any(r.page_id == second for r in results)
    lineage = system.manager.get_memory_lineage(first)
    assert lineage["source_text_immutable"] is True
    assert any(r["target_page_id"] == second for r in lineage["relationships"])


def test_circular_dependency_terminates(system: CognitiveMMUSystem) -> None:
    first, second, _ = _pages(system)
    graph = system.manager.page_graph
    graph.add_relationship(first, second, "DEPENDS_ON", 0.9)
    graph.add_relationship(second, first, "DEPENDS_ON", 0.9)
    chain = graph.get_dependency_chain(first, max_depth=8)
    assert len(chain) <= 8
    assert len(chain) == len(set(chain))
