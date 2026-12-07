"""Configurable token counting.

When tiktoken is available the counts are exact for the configured BPE.
Otherwise a deterministic whitespace/word tokenizer is used and counts are
reported as approximate. Every context report states which mode is active.
"""
from __future__ import annotations

import re
from typing import Any

from .exceptions import CognitiveMMUError

_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class Tokenizer:
    """Thin wrapper around an exact BPE tokenizer with an offline fallback."""

    def __init__(self, backend: str = "auto", model: str = "cl100k_base") -> None:
        self.model = model
        self.backend = "whitespace"
        self.exact = False
        self._bpe: Any = None
        if backend in {"auto", "tiktoken"}:
            try:
                import tiktoken  # type: ignore

                self._bpe = tiktoken.get_encoding(model)
                self.backend = "tiktoken"
                self.exact = True
            except Exception:
                # Missing package or missing offline encoding data: degrade cleanly.
                if backend == "tiktoken":
                    # Explicit request still degrades, but is reported as approximate.
                    pass
                self._bpe = None
        elif backend == "whitespace":
            self._bpe = None
        else:
            raise CognitiveMMUError(f"Unknown tokenizer backend: {backend}")

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._bpe is not None:
            return len(self._bpe.encode(text, disallowed_special=()))
        return len(_WORD_RE.findall(text))

    def encode(self, text: str) -> list[int]:
        """Token ids for exact cache identity (or deterministic mock ids)."""
        if not text:
            return []
        if self._bpe is not None:
            return list(self._bpe.encode(text, disallowed_special=()))
        import hashlib

        result = []
        for token in _WORD_RE.findall(text):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            result.append(int.from_bytes(digest[:4], "big"))
        return result

    def truncate(self, text: str, max_tokens: int) -> str:
        """Return the prefix of ``text`` that fits in ``max_tokens`` tokens."""
        if max_tokens <= 0 or not text:
            return ""
        if self.count(text) <= max_tokens:
            return text
        if self._bpe is not None:
            ids = self._bpe.encode(text, disallowed_special=())[:max_tokens]
            return self._bpe.decode(ids)
        parts = _WORD_RE.findall(text)[:max_tokens]
        return "".join(parts) if text.replace(" ", "") == "".join(parts) else " ".join(parts)

    def info(self) -> dict:
        return {
            "backend": self.backend,
            "model": self.model,
            "exact": self.exact,
            "counting_mode": "exact" if self.exact else "approximate",
        }
