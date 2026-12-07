"""Explicit page-fault inference orchestration.

The model emits a deterministic control token. The loop intercepts it *before*
it reaches the user, resolves the fault through the memory manager, rebuilds
the L1 context, and issues a fresh model call. This is a new generation
request with a modified context; it does not resume an unchanged KV cache.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from ..core.config import Settings
from ..memory.memory_manager import FaultResult, SemanticMemoryManager
from ..memory.page import PAGE_ID_RE
from .model_interface import ChatModel
from .prompt_builder import PromptBuilder


@dataclass
class InferenceResult:
    answer: str
    success: bool
    stop_reason: str
    rounds: int
    page_faults: list[dict[str, Any]] = field(default_factory=list)
    fault_events: list[dict[str, Any]] = field(default_factory=list)
    context_tokens: list[int] = field(default_factory=list)
    max_l1_tokens: int = 0
    elapsed_ms: float = 0.0
    memory_state: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "success": self.success,
            "stop_reason": self.stop_reason,
            "rounds": self.rounds,
            "page_faults": self.page_faults,
            "fault_events": self.fault_events,
            "context_tokens": self.context_tokens,
            "max_l1_tokens": self.max_l1_tokens,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "memory_state": self.memory_state,
        }


class InferenceLoop:
    def __init__(
        self,
        manager: SemanticMemoryManager,
        model: ChatModel,
        settings: Settings | None = None,
        prompt_builder: PromptBuilder | None = None,
    ) -> None:
        self.manager = manager
        self.model = model
        self.settings = settings or manager.settings
        self.prompt_builder = prompt_builder or PromptBuilder()

    async def run(
        self,
        task: str,
        conversation: list[dict[str, str]] | None = None,
    ) -> InferenceResult:
        start = time.perf_counter()
        history: list[dict[str, str]] = list(conversation or [])
        faults: list[dict[str, Any]] = []
        fault_events: list[dict[str, Any]] = []
        context_tokens: list[int] = []
        request_counts: dict[str, int] = {}
        dependencies: set[str] = set()
        last_clean = ""
        stop_reason = "max_rounds"
        success = False

        for round_number in range(1, self.settings.max_inference_rounds + 1):
            snapshot = self.manager.build_context(
                goal=task, conversation=history, query=task,
                instructions=self.prompt_builder.system_instructions(),
            )
            context_tokens.append(snapshot.total_tokens)
            response = await self.model.chat(
                self.prompt_builder.build_messages(snapshot),
                max_tokens=self.settings.page_size * 2,
                temperature=0.0,
            )
            parsed = self.prompt_builder.parse_control_tokens(response.content)
            last_clean = parsed.clean_text
            if parsed.clean_text:
                history.append({"role": "assistant", "content": parsed.clean_text})

            if not parsed.has_requests:
                success = True
                stop_reason = "final"
                break

            if parsed.malformed_count:
                fault_events.append(
                    {
                        "status": "malformed_control_sequence",
                        "count": parsed.malformed_count,
                    }
                )
                history.append(
                    self.prompt_builder.fault_feedback(
                        "UNKNOWN", "malformed_control_sequence",
                        "Use exactly [[FETCH_PAGE:PAGE_XXXXXX]]",
                    )
                )

            for raw_id in parsed.requests:
                if len(faults) >= self.settings.max_page_faults:
                    stop_reason = "page_fault_limit"
                    break
                page_id = raw_id.strip()
                request_counts[page_id] = request_counts.get(page_id, 0) + 1
                if not PAGE_ID_RE.match(page_id):
                    fault_events.append(
                        {"page_id": page_id, "status": "invalid_page_id"}
                    )
                    history.append(
                        self.prompt_builder.fault_feedback(
                            page_id, "invalid_page_id", "Expected PAGE_NNNNNN"
                        )
                    )
                    continue
                if request_counts[page_id] > self.settings.max_duplicate_fetches:
                    fault_events.append(
                        {"page_id": page_id, "status": "duplicate_fetch_rejected"}
                    )
                    history.append(
                        self.prompt_builder.fault_feedback(
                            page_id, "duplicate_fetch_rejected",
                            "Page already requested repeatedly",
                        )
                    )
                    continue
                if page_id in dependencies:
                    fault_events.append(
                        {"page_id": page_id, "status": "already_loaded"}
                    )
                    history.append(
                        self.prompt_builder.fault_feedback(page_id, "already_loaded")
                    )
                    continue

                result: FaultResult = self.manager.fetch_page(
                    page_id, query=task, dependencies=set(dependencies)
                )
                faults.append(result.to_dict())
                fault_events.append(result.to_dict())
                if result.status == "loaded":
                    dependencies.add(page_id)
                    history.append(
                        self.prompt_builder.fault_feedback(
                            page_id, "loaded", f"slot {result.slot}"
                        )
                    )
                else:
                    detail = result.message or result.status
                    history.append(
                        self.prompt_builder.fault_feedback(page_id, result.status, detail)
                    )
            if stop_reason == "page_fault_limit":
                break
        else:
            stop_reason = "max_rounds"

        elapsed = (time.perf_counter() - start) * 1000.0
        answer = last_clean or (
            "No final answer produced; the task hit an inference limit."
        )
        if stop_reason != "final":
            answer += f"\n[inference stopped: {stop_reason}]"
        return InferenceResult(
            answer=answer,
            success=success,
            stop_reason=stop_reason,
            rounds=min(len(context_tokens), self.settings.max_inference_rounds),
            page_faults=faults,
            fault_events=fault_events,
            context_tokens=context_tokens,
            max_l1_tokens=self.settings.max_l1_tokens,
            elapsed_ms=elapsed,
            memory_state=self.manager.get_memory_state(),
        )
