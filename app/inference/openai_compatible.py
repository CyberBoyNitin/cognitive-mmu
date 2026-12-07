"""Configurable OpenAI-compatible HTTP client (works with local servers)."""
from __future__ import annotations

from typing import Any

import httpx

from .model_interface import ChatModel, ModelResponse


class OpenAICompatibleModel(ChatModel):
    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model: str = "mock",
        timeout_seconds: float = 60.0,
        name: str = "openai-compatible",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.name = name

    async def chat(
        self, messages: list[dict[str, str]], **kwargs: Any
    ) -> ModelResponse:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": float(kwargs.get("temperature", 0.0)),
        }
        if kwargs.get("max_tokens") is not None:
            payload["max_tokens"] = int(kwargs["max_tokens"])
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions", json=payload, headers=headers
            )
            response.raise_for_status()
            data = response.json()
        choice = data["choices"][0]
        return ModelResponse(
            content=choice["message"].get("content") or "",
            finish_reason=choice.get("finish_reason") or "stop",
            model=data.get("model", self.model),
            usage=data.get("usage", {}),
        )
