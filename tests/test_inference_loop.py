from __future__ import annotations

import asyncio

from app.inference.inference_loop import InferenceLoop
from app.inference.mock_model import MockModel
from app.system import CognitiveMMUSystem

from conftest import long_text


def _multi_hop(system: CognitiveMMUSystem) -> tuple[list[str], InferenceLoop, MockModel]:
    ids = []
    for index in range(3):
        result = system.manager.allocate_page(
            long_text(35, prefix=f"hop_{index}"), source_name=f"hop_{index}.txt"
        )
        ids.append(result.pages[0].page_id)
    model = MockModel.from_fetch_plan(ids, "Combined answer from three pages")
    return ids, InferenceLoop(system.manager, model, system.settings), model


def test_mock_model_supports_end_to_end_inference(system: CognitiveMMUSystem) -> None:
    ids, loop, model = _multi_hop(system)
    result = asyncio.run(loop.run("Solve the three-hop task"))
    assert result.success
    assert result.rounds == 4
    assert len(result.page_faults) == 3
    assert all(f["status"] == "loaded" for f in result.page_faults)
    assert all(pid in system.manager.active for pid in ids)
    assert result.answer == "Combined answer from three pages"
    assert len(model.calls) == 4
    assert result.memory_state["page_faults"]["successful"] == 3
    assert all(tokens <= system.settings.max_l1_tokens for tokens in result.context_tokens)


def test_control_tokens_never_reach_final_output(system: CognitiveMMUSystem) -> None:
    ids = [system.manager.allocate_page(long_text(30), source_name="x.txt").pages[0].page_id]
    model = MockModel.from_fetch_plan(ids, "clean final answer")
    result = asyncio.run(InferenceLoop(system.manager, model, system.settings).run("task"))
    assert "[[" not in result.answer
    assert result.answer == "clean final answer"


def test_conversation_state_is_bounded(system: CognitiveMMUSystem) -> None:
    ids, loop, model = _multi_hop(system)
    conversation = [{"role": "user", "content": "older turn " * 400}]
    asyncio.run(loop.run("task", conversation))
    final_system_message = model.calls[-1][0]["content"]
    assert "RECENT CONVERSATION" in final_system_message
    assert system.manager.last_context is not None
    assert system.manager.last_context.total_tokens <= system.settings.max_l1_tokens
    assert "CURRENT USER GOAL" in model.calls[-1][1]["content"]


def test_fetched_pages_are_protected_during_a_call(system: CognitiveMMUSystem) -> None:
    ids, loop, _ = _multi_hop(system)
    result = asyncio.run(loop.run("task"))
    assert result.success
    assert system.manager.metrics["evictions_total"] == 0
    assert all(pid in system.manager.active for pid in ids)
