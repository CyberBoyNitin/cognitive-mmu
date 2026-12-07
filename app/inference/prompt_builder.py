"""Prompt construction, untrusted-content framing, and control-token parsing."""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..core.context_manager import PROTECTED_INSTRUCTIONS, ContextSnapshot

_FETCH_RE = re.compile(r"\[\[FETCH_PAGE:([^\]\n]*)\]\]")
_MALFORMED_RE = re.compile(r"\[\[FETCH_PAGE:|\[\[FETCH_PAGE\[")


@dataclass
class ControlParse:
    clean_text: str
    requests: list[str]
    malformed_count: int

    @property
    def has_requests(self) -> bool:
        return bool(self.requests) or self.malformed_count > 0


class PromptBuilder:
    def __init__(self, instructions: str = PROTECTED_INSTRUCTIONS) -> None:
        self.instructions = instructions

    def system_instructions(self) -> str:
        return self.instructions

    def build_messages(self, snapshot: ContextSnapshot) -> list[dict[str, str]]:
        return [dict(m) for m in snapshot.messages]

    @staticmethod
    def fault_feedback(
        page_id: str, status: str, detail: str = ""
    ) -> dict[str, str]:
        text = f"PAGE_FAULT_RESULT: {page_id} -> {status}"
        if detail:
            text += f" ({detail})"
        text += ". Continue the task using the page table and active pages; do not invent content."
        return {"role": "user", "content": text}

    @staticmethod
    def parse_control_tokens(text: str) -> ControlParse:
        """Extract fetch requests and strip them from user-facing output."""
        requests = [m.strip() for m in _FETCH_RE.findall(text)]
        clean = _FETCH_RE.sub("", text)
        clean = re.sub(r"\n{3,}", "\n\n", clean).strip()
        malformed = len(_MALFORMED_RE.findall(text)) - len(requests)
        return ControlParse(
            clean_text=clean,
            requests=requests,
            malformed_count=max(0, malformed),
        )
