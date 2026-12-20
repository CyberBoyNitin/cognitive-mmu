"""Real local LLM adapter for end-to-end validation (no hosted credentials)."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

_MODEL: Any = None
_TOKENIZER: Any = None
_ERROR: str | None = None


def _load() -> tuple[Any, Any]:
    global _MODEL, _TOKENIZER, _ERROR
    if _MODEL is not None:
        return _MODEL, _TOKENIZER
    if _ERROR:
        raise RuntimeError(_ERROR)
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_id = "sshleifer/tiny-gpt2"
        _TOKENIZER = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        _MODEL = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True)
        _MODEL.eval()
        if _TOKENIZER.pad_token_id is None:
            _TOKENIZER.pad_token = _TOKENIZER.eos_token
        return _MODEL, _TOKENIZER
    except Exception as exc:
        _ERROR = f"{type(exc).__name__}: {exc}"
        raise


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    model: str
    provider: str = "local-transformers"
    cost_usd: float = 0.0


class LocalTransformersChat:
    """Greedy local causal LM; real weights, deterministic settings."""

    model = "sshleifer/tiny-gpt2"

    def chat(self, prompt: str, max_new_tokens: int = 24) -> LLMResponse:
        import torch

        model, tokenizer = _load()
        started = time.perf_counter()
        encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        prompt_tokens = int(encoded["input_ids"].shape[-1])
        with torch.no_grad():
            output = model.generate(
                **encoded, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        completion_tokens = max(0, int(output.shape[-1]) - prompt_tokens)
        text = tokenizer.decode(output[0][prompt_tokens:], skip_special_tokens=True)
        return LLMResponse(
            text=text, prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            model=self.model,
        )


def capabilities() -> dict[str, Any]:
    try:
        _load()
        available = True
        error = None
    except Exception as exc:
        available = False
        error = str(exc)
    return {
        "provider": "local-transformers",
        "model": LocalTransformersChat.model,
        "available": available,
        "error": error,
        "hosted_provider_available": False,
        "note": "Hosted path requires MODEL_BASE_URL/MODEL_API_KEY/MODEL_NAME.",
    }
