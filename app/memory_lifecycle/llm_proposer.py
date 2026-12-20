"""Optional LLM consolidation proposer: output is an untrusted proposal."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

from ..core.config import Settings


@dataclass
class LLMProposal:
    proposed_type: str
    content: dict[str, Any]
    source_refs: list[str]
    source_type: str = "MODEL_GENERATED"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    raw_output: str = ""

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


class LLMConsolidationProposer:
    """Loads a local instruction model and emits *untrusted* proposals.

    Governance gates, provenance and promotion policies still decide whether
    any proposal becomes durable memory. No model weights are modified.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.model_id = self.settings.consolidation_model
        self._model: Any = None
        self._tokenizer: Any = None
        self._error: str | None = None
        self._available: bool | None = None

    @property
    def available(self) -> bool:
        if self._available is not None:
            return self._available
        if not self.settings.enable_llm_consolidation:
            self._available = False
            return False
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # type: ignore
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            self._available = False
            return False
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, local_files_only=True
            )
            self._model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_id, local_files_only=True
            )
            self._model.eval()
            self._available = True
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            self._available = False
        return self._available

    def _parse(self, text: str) -> dict[str, str] | None:
        if "|" in text:
            parts = [part.strip() for part in re.split(r"[|]", text)[:3]]
            if len(parts) == 3 and all(parts):
                return {"subject": parts[0], "predicate": parts[1], "object": parts[2]}
        words = [w for w in re.findall(r"[A-Za-z_][A-Za-z0-9_-]*", text) if w]
        if len(words) < 3:
            return None
        return {
            "subject": words[0],
            "predicate": words[1],
            "object": " ".join(words[2:8]),
        }

    def propose(self, episode: dict[str, Any]) -> LLMProposal | None:
        if not self.available:
            return None
        prompt = (
            "Extract one reusable fact from the experience. "
            "Reply exactly as SUBJECT | PREDICATE | OBJECT. "
            "Experience: " + str(episode.get("summary", ""))[:400]
        )
        started = time.perf_counter()
        try:
            import torch

            encoded = self._tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=256
            )
            prompt_tokens = int(encoded["input_ids"].shape[-1])
            with torch.no_grad():
                output = self._model.generate(
                    **encoded, max_new_tokens=32, do_sample=False
                )
            completion_tokens = max(0, int(output.shape[-1]) - prompt_tokens)
            text = self._tokenizer.decode(output[0], skip_special_tokens=True)
        except Exception:
            return None
        content = self._parse(text)
        if content is None or content["subject"].upper() == "NONE":
            return None
        return LLMProposal(
            proposed_type="SEMANTIC_FACT",
            content=content,
            source_refs=list(episode.get("event_ids", [])),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            raw_output=text[:300],
        )
