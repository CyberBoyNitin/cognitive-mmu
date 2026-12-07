"""Experimental attention observation (optional, never a dependency).

Decoder-only models expose self-attention over the whole context, not a
cross-attention mechanism over an external page table. Backends may not expose
attention tensors at all, and attention magnitude does not prove semantic need.
This module only emits a signal when a real backend supplies real tensors.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from ..core.config import Settings

EventFn = Callable[[str, dict[str, Any]], None]


@dataclass
class AttentionCapabilities:
    attention_available: bool = False
    attention_backend: str = "unsupported"
    attention_layers_observed: int = 0
    attention_heads_observed: int = 0
    observation_method: str = "none"
    note: str = "No backend supplied real attention tensors."

    def to_dict(self) -> dict[str, Any]:
        return {
            "attention_available": self.attention_available,
            "attention_backend": self.attention_backend,
            "attention_layers_observed": self.attention_layers_observed,
            "attention_heads_observed": self.attention_heads_observed,
            "observation_method": self.observation_method,
            "note": self.note,
        }


@dataclass
class AttentionSignal:
    page_id: str
    score: float
    layers_observed: int
    heads_observed: int
    generation_step: int
    method: str = "descriptor_span_attention"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "score": round(self.score, 6),
            "layers_observed": self.layers_observed,
            "heads_observed": self.heads_observed,
            "generation_step": self.generation_step,
            "method": self.method,
            "metadata": self.metadata,
            "calibrated_probability": False,
        }


class AttentionObserver:
    """Facade that degrades to a no-op when attention is unavailable."""

    def __init__(
        self,
        settings: Settings | None = None,
        adapter: Any = None,
        enabled: bool | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.enabled = (
            self.settings.enable_attention_observer if enabled is None else enabled
        )
        self.adapter = adapter
        self.signals: list[AttentionSignal] = []
        self.event_fn: EventFn | None = None

    def capabilities(self) -> AttentionCapabilities:
        if not self.enabled:
            return AttentionCapabilities(
                note="Attention observer disabled by configuration; demand paging continues normally."
            )
        if self.adapter is None:
            return AttentionCapabilities()
        return self.adapter.capabilities()

    def observe(
        self,
        messages: list[dict[str, str]],
        generated_text: str = "",
        generation_step: int = 0,
        descriptor_spans: dict[str, tuple[int, int]] | None = None,
    ) -> list[AttentionSignal]:
        capabilities = self.capabilities()
        if not capabilities.attention_available or self.adapter is None:
            return []
        try:
            signals = self.adapter.observe(
                messages, generated_text, generation_step, descriptor_spans or {}
            )
        except Exception as exc:
            signals = []
            if self.event_fn:
                self.event_fn(
                    "ATTENTION_SIGNAL_RECORDED",
                    {"status": "error", "error": f"{type(exc).__name__}: {exc}"},
                )
        for signal in signals:
            self.signals.append(signal)
            if self.event_fn:
                self.event_fn("ATTENTION_SIGNAL_RECORDED", signal.to_dict())
        return signals

    def stats(self) -> dict[str, Any]:
        return {
            "capabilities": self.capabilities().to_dict(),
            "signals_recorded": len(self.signals),
            "page_signals": {
                s.page_id: round(s.score, 6)
                for s in self.signals[-20:]
            },
        }


class HuggingFaceAttentionAdapter:
    """Optional research adapter. Requires an attached model and real tensors."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.model: Any = None
        self.tokenizer: Any = None
        self.backend = "huggingface-transformers"
        self._dependency_error: str | None = None
        try:
            import transformers  # noqa: F401  # type: ignore
        except Exception as exc:
            self._dependency_error = f"{type(exc).__name__}: {exc}"

    def attach(self, model: Any, tokenizer: Any) -> None:
        self.model = model
        self.tokenizer = tokenizer

    def capabilities(self) -> AttentionCapabilities:
        if self._dependency_error:
            return AttentionCapabilities(
                note=f"transformers unavailable: {self._dependency_error}"
            )
        if self.model is None:
            return AttentionCapabilities(
                attention_backend=self.backend,
                note="No model attached; no attention tensors have been observed."
            )
        config = getattr(self.model, "config", None)
        output_attentions = bool(getattr(config, "output_attentions", False))
        return AttentionCapabilities(
            attention_available=output_attentions,
            attention_backend=self.backend,
            attention_layers_observed=int(getattr(config, "num_hidden_layers", 0))
            if output_attentions else 0,
            attention_heads_observed=int(getattr(config, "num_attention_heads", 0))
            if output_attentions else 0,
            observation_method="descriptor_span_self_attention" if output_attentions else "none",
            note=(
                "Self-attention over context tokens only; not cross-attention over "
                "an independent page table. Scores are uncalibrated."
                if output_attentions else "Model backend does not expose attention tensors."
            ),
        )

    def observe(
        self,
        messages: list[dict[str, str]],
        generated_text: str = "",
        generation_step: int = 0,
        descriptor_spans: dict[str, tuple[int, int]] | None = None,
    ) -> list[AttentionSignal]:
        capabilities = self.capabilities()
        if not capabilities.attention_available or not descriptor_spans:
            return []
        text = "\n".join(m["content"] for m in messages)
        encoded = self.tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        )
        output = self.model(**encoded, output_attentions=True, use_cache=False)
        attentions = getattr(output, "attentions", None)
        if attentions is None:
            return []
        return aggregate_attention(
            attentions,
            descriptor_spans,
            generation_step,
            capabilities.attention_layers_observed,
            capabilities.attention_heads_observed,
        )


def aggregate_attention(
    attentions: Any,
    descriptor_spans: dict[str, tuple[int, int]],
    generation_step: int = 0,
    layers: int = 0,
    heads: int = 0,
) -> list[AttentionSignal]:
    """Aggregate real attention tensors into uncalibrated page signals.

    ``attentions`` is a sequence of tensors shaped
    ``(batch, heads, query_len, key_len)``. Only descriptor token spans are
    summed; no value is invented when spans or tensors are absent.
    """
    import numpy as np

    signals: list[AttentionSignal] = []
    if attentions is None or not descriptor_spans:
        return signals
    try:
        tensor = attentions[-1][0].detach().cpu().numpy()
    except AttributeError:
        tensor = np.asarray(attentions[-1])
    if tensor.ndim != 3:
        return signals
    for page_id, (start, end) in sorted(descriptor_spans.items()):
        if start < 0 or end <= start or end > tensor.shape[-1]:
            continue
        mass = float(tensor[:, :, start:end].sum())
        normalized = mass / max(1.0, tensor.shape[-1] * tensor.shape[0] * tensor.shape[1])
        signals.append(
            AttentionSignal(
                page_id=page_id,
                score=min(1.0, normalized),
                layers_observed=layers or len(attentions),
                heads_observed=heads or tensor.shape[0],
                generation_step=generation_step,
                metadata={"source": "real_attention_tensors", "span": [start, end]},
            )
        )
    return signals
