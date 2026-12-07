"""Deterministic model for end-to-end tests and reproducible benchmarks."""
from __future__ import annotations

from typing import Any, Callable

from .model_interface import ChatModel, ModelResponse

Responder = Callable[[list[dict[str, str]]], str]


class MockModel(ChatModel):
    """Returns scripted responses or delegates to a deterministic responder."""

    def __init__(
        self,
        responses: list[str] | None = None,
        responder: Responder | None = None,
        name: str = "mock-model",
        model: str = "mock",
    ) -> None:
        self.responses = list(responses or [])
        self.responder = responder
        self.name = name
        self._model_id = model
        self.calls: list[list[dict[str, str]]] = []

    @classmethod
    def from_fetch_plan(cls, fetch_ids: list[str], final_answer: str) -> "MockModel":
        responses = [f"[[FETCH_PAGE:{pid}]]" for pid in fetch_ids] + [final_answer]
        return cls(responses=responses)

    async def chat(
        self, messages: list[dict[str, str]], **kwargs: Any
    ) -> ModelResponse:
        self.calls.append([dict(m) for m in messages])
        if self.responder is not None:
            content = self.responder(messages)
        elif self.responses:
            content = self.responses.pop(0)
        else:
            content = "No further response configured."
        return ModelResponse(
            content=content, finish_reason="stop", model=self._model_id,
            usage={"prompt_tokens": sum(len(m["content"]) for m in messages)},
        )

    def reset(self, responses: list[str] | None = None) -> None:
        self.responses = list(responses or [])
        self.calls.clear()
