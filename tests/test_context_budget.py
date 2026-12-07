from __future__ import annotations

from dataclasses import replace

import pytest

from app.core.context_manager import PROTECTED_INSTRUCTIONS
from app.core.exceptions import ContextBudgetExceeded
from app.system import CognitiveMMUSystem

from conftest import long_text


def test_context_includes_all_sections_and_respects_budget(system: CognitiveMMUSystem) -> None:
    result = system.manager.allocate_page(long_text(120), source_name="ctx.txt")
    system.manager.fetch_page(result.pages[0].page_id)
    conversation = [
        {"role": "user", "content": f"old turn {index} " * 100} for index in range(20)
    ]
    snapshot = system.manager.build_context("Summarize the topic.", conversation)
    assert snapshot.total_tokens <= snapshot.budget
    assert snapshot.tokens["system"] > 0
    assert snapshot.tokens["page_table"] >= 0
    assert snapshot.tokens["active_pages"] > 0
    joined = "\n".join(m["content"] for m in snapshot.messages)
    assert "CURRENT USER GOAL" in joined
    assert "Summarize the topic." in joined
    assert "SEMANTIC PAGE TABLE" in joined
    assert "old turn" in joined
    assert snapshot.report().startswith("L1 CONTEXT ASSEMBLY")


def test_protected_instructions_and_goal_never_dropped(system: CognitiveMMUSystem) -> None:
    conversation = [{"role": "user", "content": "noise " * 5000}]
    snapshot = system.manager.build_context("KEEP THIS GOAL", conversation)
    assert "KEEP THIS GOAL" in snapshot.messages[-1]["content"]
    assert PROTECTED_INSTRUCTIONS[:40] in snapshot.messages[0]["content"]
    assert snapshot.total_tokens <= snapshot.budget


def test_undersized_budget_raises_instead_of_silently_overflowing(settings) -> None:
    tiny = replace(settings, max_l1_tokens=120, page_table_token_budget=40)
    system = CognitiveMMUSystem.create(tiny)
    try:
        with pytest.raises(ContextBudgetExceeded):
            system.manager.build_context("A goal that is far too long for this " * 20)
    finally:
        system.close()


def test_page_overflow_is_reported(system: CognitiveMMUSystem) -> None:
    small = replace(system.settings, page_table_token_budget=64, max_l1_tokens=700)
    system.manager.settings = small
    system.manager.context.max_tokens = 700
    pages = []
    for index in range(6):
        pages.append(
            system.manager.allocate_page(long_text(60, prefix=f"p{index}"), source_name=f"p{index}.txt")
            .pages[0]
        )
    for page in pages:
        system.manager.fetch_page(page.page_id)
    snapshot = system.manager.build_context("Which topics are available?")
    assert snapshot.total_tokens <= 700
    assert len(snapshot.included_page_ids) < len(pages)
    assert snapshot.overflow_page_ids
    assert "budget" in snapshot.report() or "Pages skipped" in snapshot.report()


def test_token_counter_reports_exact_mode(system: CognitiveMMUSystem) -> None:
    info = system.tokenizer.info()
    assert info["exact"] in {True, False}
    assert info["counting_mode"] in {"exact", "approximate"}
    assert system.tokenizer.count("hello world") > 0
