"""Prompt construction, untrusted-content framing, and control-token parsing."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..core.context_manager import PROTECTED_INSTRUCTIONS, ContextSnapshot

_FETCH_RE = re.compile(r"\[\[FETCH_PAGE:([^\]\n]*)\]\]")
_SEARCH_RE = re.compile(r"\[\[SEARCH_MEMORY:([^\]\n]*)\]\]")
_MALFORMED_RE = re.compile(
    r"\[\[FETCH_PAGE:|\[\[FETCH_PAGE\[|\[\[SEARCH_MEMORY:|\[\[SEARCH_MEMORY\["
)


@dataclass
class ControlParse:
    clean_text: str
    requests: list[str]
    malformed_count: int
    search_queries: list[str] = field(default_factory=list)

    @property
    def has_requests(self) -> bool:
        return bool(self.requests) or bool(self.search_queries) or self.malformed_count > 0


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
    def search_feedback(query: str, results: list[Any]) -> dict[str, str]:
        lines = [f"MEMORY_SEARCH_RESULT: {query}"]
        for result in results[:8]:
            lines.append(
                f"- {result.page_id} | {result.descriptor} | {getattr(result, 'method', 'hybrid')}"
            )
        lines.append("Descriptors only. Request a full page with [[FETCH_PAGE:PAGE_ID]] if needed.")
        return {"role": "user", "content": "\n".join(lines)}

    @staticmethod
    def parse_control_tokens(text: str) -> ControlParse:
        """Extract fetch requests and strip them from user-facing output."""
        requests = [m.strip() for m in _FETCH_RE.findall(text)]
        searches = [m.strip() for m in _SEARCH_RE.findall(text)]
        clean = _FETCH_RE.sub("", text)
        clean = _SEARCH_RE.sub("", clean)
        clean = re.sub(r"\n{3,}", "\n\n", clean).strip()
        malformed = (
            len(_MALFORMED_RE.findall(text)) - len(requests) - len(searches)
        )
        return ControlParse(
            clean_text=clean,
            requests=requests,
            search_queries=searches,
            malformed_count=max(0, malformed),
        )
