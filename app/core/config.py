"""Configuration for Cognitive MMU v0.1.

All tunables are read from environment variables with sensible CPU-only defaults.
No credentials or secrets are ever hard-coded.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Settings:
    """Runtime configuration.

    Token budgets are strict: assembly never returns a context above
    ``max_l1_tokens``.
    """

    max_l1_tokens: int = _env_int("CMMU_MAX_L1_TOKENS", 4096)
    page_size: int = _env_int("CMMU_PAGE_SIZE", 512)
    max_active_page_slots: int = _env_int("CMMU_MAX_ACTIVE_PAGE_SLOTS", 4)
    max_l2_pages: int = _env_int("CMMU_MAX_L2_PAGES", 64)
    page_table_token_budget: int = _env_int("CMMU_PAGE_TABLE_TOKENS", 512)
    serialization_overhead_tokens: int = _env_int("CMMU_SERIALIZATION_OVERHEAD_TOKENS", 48)

    tokenizer_backend: str = os.environ.get("CMMU_TOKENIZER", "auto")
    tokenizer_model: str = os.environ.get("CMMU_TOKENIZER_MODEL", "cl100k_base")

    db_path: Path = Path(os.environ.get("CMMU_DB_PATH", str(_ROOT / "data" / "cognitive_mmu.db")))
    documents_dir: Path = Path(os.environ.get("CMMU_DOCUMENTS_DIR", str(_ROOT / "data" / "documents")))

    embedding_enabled: bool = _env_bool("CMMU_EMBEDDINGS_ENABLED", False)
    embedding_model: str = os.environ.get(
        "CMMU_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )

    # Inference orchestration limits (anti-infinite-loop guards).
    max_page_faults: int = _env_int("CMMU_MAX_PAGE_FAULTS", 12)
    max_inference_rounds: int = _env_int("CMMU_MAX_INFERENCE_ROUNDS", 12)
    max_duplicate_fetches: int = _env_int("CMMU_MAX_DUPLICATE_FETCHES", 2)

    # Weighted eviction heuristic weights.
    eviction_w_recency: float = _env_float("CMMU_EVICTION_W_RECENCY", 1.0)
    eviction_w_frequency: float = _env_float("CMMU_EVICTION_W_FREQUENCY", 1.0)
    eviction_w_relevance: float = _env_float("CMMU_EVICTION_W_RELEVANCE", 1.5)
    eviction_w_importance: float = _env_float("CMMU_EVICTION_W_IMPORTANCE", 1.0)
    recency_tau_seconds: float = _env_float("CMMU_RECENCY_TAU_SECONDS", 120.0)

    log_level: str = os.environ.get("CMMU_LOG_LEVEL", "INFO")

    model_base_url: str = os.environ.get("MODEL_BASE_URL", "http://127.0.0.1:8000/v1")
    model_api_key: str = os.environ.get("MODEL_API_KEY", "")
    model_name: str = os.environ.get("MODEL_NAME", "mock")
    model_timeout_seconds: float = _env_float("MODEL_TIMEOUT_SECONDS", 60.0)

    @classmethod
    def from_env(cls) -> "Settings":
        return cls()

    def ensure_directories(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.documents_dir.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["db_path"] = str(self.db_path)
        data["documents_dir"] = str(self.documents_dir)
        return data
