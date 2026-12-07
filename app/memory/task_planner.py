"""Task representation and query decomposition for predictive paging.

A planner identifies *information requirements*. It never claims to have
retrieved evidence and never invents source content. The rule-based planner is
the default so prediction works without any LLM provider.
"""
from __future__ import annotations

import asyncio
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from ..inference.model_interface import ChatModel

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "find", "how", "identify", "in", "into", "is", "it", "locate", "of",
    "on", "or", "propose", "show", "the", "to", "what", "when", "where", "which",
    "why", "with", "would", "you", "explain", "investigate", "inspect", "please",
}
_SPLIT_RE = re.compile(r";|\bthen\b|\bfollowed by\b|,\s+(?=[a-z])|\s+and\s+", re.I)
_ENTITY_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_-]{2,}\b")


@dataclass
class Subgoal:
    id: str
    text: str
    keywords: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "keywords": self.keywords,
            "entities": self.entities,
        }


@dataclass
class TaskRepresentation:
    task_id: str
    raw_task: str
    subgoals: list[Subgoal] = field(default_factory=list)
    search_intents: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "raw_task": self.raw_task,
            "subgoals": [s.to_dict() for s in self.subgoals],
            "search_intents": self.search_intents,
            "created_at": self.created_at,
            "version": self.version,
        }


class TaskPlanner(ABC):
    @abstractmethod
    def plan(
        self, task: str, conversation: list[dict[str, str]] | None = None
    ) -> TaskRepresentation:
        raise NotImplementedError


class RuleBasedTaskPlanner(TaskPlanner):
    """Deterministic splitter: conjunctions and punctuation mark subgoals."""

    def plan(
        self, task: str, conversation: list[dict[str, str]] | None = None
    ) -> TaskRepresentation:
        segments = [s.strip() for s in _SPLIT_RE.split(task) if len(s.strip()) >= 3]
        if not segments:
            segments = [task.strip()]
        subgoals: list[Subgoal] = []
        for index, segment in enumerate(segments[:8], start=1):
            words = _ENTITY_RE.findall(segment)
            keywords = [w.lower() for w in words if w.lower() not in _STOPWORDS and len(w) > 2]
            entities = [
                w for w in words
                if re.search(r"\d", w) or (w[:1].isupper() and w[1:2].islower())
            ]
            subgoals.append(
                Subgoal(
                    id=f"SG_{index:02d}", text=segment,
                    keywords=list(dict.fromkeys(keywords))[:10],
                    entities=list(dict.fromkeys(entities))[:6],
                )
            )
        return TaskRepresentation(
            task_id=uuid4().hex[:12], raw_task=task, subgoals=subgoals
        )


class LLMTaskPlanner(TaskPlanner):
    """Optional model-backed planner that falls back to rules on any failure."""

    def __init__(self, model: ChatModel, fallback: TaskPlanner | None = None) -> None:
        self.model = model
        self.fallback = fallback or RuleBasedTaskPlanner()

    def plan(
        self, task: str, conversation: list[dict[str, str]] | None = None
    ) -> TaskRepresentation:
        import json

        prompt = (
            "Split the following task into at most 6 information requirements. "
            "Return JSON: {\"subgoals\": [\"requirement 1\", ...]}. "
            "Do not answer the task and do not invent facts.\nTASK: " + task
        )
        try:
            response = asyncio.run(
                self.model.chat([{"role": "user", "content": prompt}], temperature=0.0)
            )
            data = json.loads(response.content)
            texts = [str(t) for t in data["subgoals"][:6] if str(t).strip()]
            if not texts:
                raise ValueError("empty subgoal list")
            base = self.fallback.plan(task, conversation)
            base.subgoals = [
                Subgoal(id=f"SG_{i:02d}", text=t,
                        keywords=[w.lower() for w in _ENTITY_RE.findall(t)][:10])
                for i, t in enumerate(texts, start=1)
            ]
            return base
        except Exception:
            return self.fallback.plan(task, conversation)
