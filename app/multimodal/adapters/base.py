"""Capability-negotiating multimodal adapter interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class MultimodalAdapter(ABC):
    name = "base"

    @abstractmethod
    def get_capabilities(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def supports(self, modality: str, operation: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def process(self, operation: str, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError
