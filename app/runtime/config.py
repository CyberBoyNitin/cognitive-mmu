"""Versioned runtime configuration with validated file/dict loading."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..core.config import Settings
from .exceptions import RuntimeConfigurationError

SUPPORTED_VERSIONS = {"1.0.0"}


@dataclass
class RuntimeConfig:
    version: str = "1.0.0"
    schema_version: int = 1
    db_path: str = "data/cognitive_mmu.db"
    documents_dir: str = "data/documents"
    media_storage_path: str = "data/media"
    default_namespace: str = "default"
    trust_retrieval_policy: str = "balanced"
    prefetch_mode: str = "conservative"
    kv_runtime: str = "mock"
    multi_agent: bool = False
    enable_multimodal: bool = True
    max_l1_tokens: int = 4096
    max_retrieval_results: int = 8
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.version not in SUPPORTED_VERSIONS:
            raise RuntimeConfigurationError(
                f"Unsupported runtime config version {self.version}"
            )
        if self.schema_version != 1:
            raise RuntimeConfigurationError("Unsupported memory schema version")
        if self.trust_retrieval_policy not in {"strict", "balanced", "exploratory"}:
            raise RuntimeConfigurationError("Invalid trust_retrieval_policy")
        if self.prefetch_mode not in {"disabled", "conservative", "aggressive"}:
            raise RuntimeConfigurationError("Invalid prefetch_mode")
        if self.kv_runtime not in {"mock", "transformers", "vllm", "lmcache"}:
            raise RuntimeConfigurationError("Invalid kv_runtime")
        if self.max_l1_tokens <= 0 or self.max_retrieval_results <= 0:
            raise RuntimeConfigurationError("Budgets must be positive")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RuntimeConfig":
        known = {key: payload[key] for key in cls.__dataclass_fields__ if key in payload}
        config = cls(**known)
        config.metadata = {
            key: value for key, value in payload.items()
            if key not in cls.__dataclass_fields__
        }
        config.validate()
        return config

    @classmethod
    def from_file(cls, path: str | Path) -> "RuntimeConfig":
        path = Path(path)
        if not path.is_file():
            raise RuntimeConfigurationError(f"Config not found: {path}")
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() in {".yaml", ".yml"}:
            try:
                import yaml  # type: ignore

                payload = yaml.safe_load(text)
            except ImportError as exc:
                raise RuntimeConfigurationError(
                    "YAML config requires PyYAML; use JSON instead"
                ) from exc
        else:
            payload = json.loads(text)
        if not isinstance(payload, dict):
            raise RuntimeConfigurationError("Config root must be a mapping")
        return cls.from_dict(payload)

    @classmethod
    def from_settings(cls, settings: Settings) -> "RuntimeConfig":
        config = cls(
            db_path=str(settings.db_path),
            documents_dir=str(settings.documents_dir),
            media_storage_path=str(settings.media_storage_path),
            trust_retrieval_policy=settings.trust_retrieval_policy,
            prefetch_mode=settings.prefetch_mode,
            kv_runtime=settings.kv_runtime,
            multi_agent=settings.enable_multi_agent_memory,
            max_l1_tokens=settings.max_l1_tokens,
        )
        config.validate()
        return config

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
