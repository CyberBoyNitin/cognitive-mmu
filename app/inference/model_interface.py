"""Model-independent chat interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ModelResponse:
    content: str
    finish_reason: str = "stop"
    model: str = "unknown"
    usage: dict[str, Any] = field(default_factory=dict)


class ChatModel(ABC):
    """Minimal async chat completion contract used by the inference loop."""

    name: str = "chat-model"

    @abstractmethod
    async def chat(
        self, messages: list[dict[str, str]], **kwargs: Any
    ) -> ModelResponse:
        raise NotImplementedError
