"""Configuration for Cognitive MMU v0.1 and v0.2.

All tunables are read from environment variables with sensible CPU-only defaults.
v0.1 variable names are preserved; v0.2 variables are additive. No credentials
or secrets are hard-coded.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

_VALID_MODES = {"disabled", "conservative", "aggressive"}


def _env_int(names: tuple[str, ...], default: int) -> int:
    for name in names:
        try:
            return int(os.environ[name])
        except (KeyError, ValueError):
            continue
    return default


def _env_float(names: tuple[str, ...], default: float) -> float:
    for name in names:
        try:
            return float(os.environ[name])
        except (KeyError, ValueError):
            continue
    return default


def _env_str(names: tuple[str, ...], default: str) -> str:
    for name in names:
        value = os.environ.get(name)
        if value is not None and value != "":
            return value
    return default


def _env_bool(names: tuple[str, ...], default: bool) -> bool:
    value = _env_str(names, "").strip().lower()
    if not value:
        return default
    return value in {"1", "true", "yes", "on"}


_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Settings:
    """Runtime configuration with validation of all numeric/enum values."""

    version: str = _env_str(("CMMU_VERSION",), "1.0.0")

    # --- v0.1 core -------------------------------------------------------
    max_l1_tokens: int = _env_int(("CMMU_MAX_L1_TOKENS", "MAX_L1_TOKENS"), 4096)
    page_size: int = _env_int(("CMMU_PAGE_SIZE", "PAGE_SIZE"), 512)
    max_active_page_slots: int = _env_int(
        ("CMMU_MAX_ACTIVE_PAGE_SLOTS", "MAX_ACTIVE_PAGE_SLOTS"), 4
    )
    max_l2_pages: int = _env_int(("CMMU_MAX_L2_PAGES",), 64)
    page_table_token_budget: int = _env_int(("CMMU_PAGE_TABLE_TOKENS",), 512)
    serialization_overhead_tokens: int = _env_int(("CMMU_SERIALIZATION_OVERHEAD_TOKENS",), 48)

    tokenizer_backend: str = _env_str(("CMMU_TOKENIZER",), "auto")
    tokenizer_model: str = _env_str(("CMMU_TOKENIZER_MODEL",), "cl100k_base")

    db_path: Path = Path(_env_str(("CMMU_DB_PATH",), str(_ROOT / "data" / "cognitive_mmu.db")))
    documents_dir: Path = Path(
        _env_str(("CMMU_DOCUMENTS_DIR",), str(_ROOT / "data" / "documents"))
    )

    embedding_enabled: bool = _env_bool(("CMMU_EMBEDDINGS_ENABLED",), False)
    embedding_model: str = _env_str(
        ("CMMU_EMBEDDING_MODEL",), "sentence-transformers/all-MiniLM-L6-v2"
    )

    max_page_faults: int = _env_int(("CMMU_MAX_PAGE_FAULTS",), 12)
    max_inference_rounds: int = _env_int(("CMMU_MAX_INFERENCE_ROUNDS",), 12)
    max_duplicate_fetches: int = _env_int(("CMMU_MAX_DUPLICATE_FETCHES",), 2)

    eviction_w_recency: float = _env_float(("CMMU_EVICTION_W_RECENCY",), 1.0)
    eviction_w_frequency: float = _env_float(("CMMU_EVICTION_W_FREQUENCY",), 1.0)
    eviction_w_relevance: float = _env_float(("CMMU_EVICTION_W_RELEVANCE",), 1.5)
    eviction_w_importance: float = _env_float(("CMMU_EVICTION_W_IMPORTANCE",), 1.0)
    recency_tau_seconds: float = _env_float(("CMMU_RECENCY_TAU_SECONDS",), 120.0)

    log_level: str = _env_str(("CMMU_LOG_LEVEL",), "INFO")

    model_base_url: str = _env_str(("MODEL_BASE_URL",), "http://127.0.0.1:8000/v1")
    model_api_key: str = os.environ.get("MODEL_API_KEY", "")
    model_name: str = _env_str(("MODEL_NAME",), "mock")
    model_timeout_seconds: float = _env_float(("MODEL_TIMEOUT_SECONDS",), 60.0)

    # --- v0.2 predictive paging -----------------------------------------
    prefetch_mode: str = _env_str(("CMMU_PREFETCH_MODE", "PREFETCH_MODE"), "conservative")
    max_prefetch_pages: int = _env_int(("CMMU_MAX_PREFETCH_PAGES", "MAX_PREFETCH_PAGES"), 2)
    max_speculative_l1_tokens: int = _env_int(
        ("CMMU_MAX_SPECULATIVE_L1_TOKENS", "MAX_SPECULATIVE_L1_TOKENS"), 512
    )
    prediction_threshold: float = _env_float(
        ("CMMU_PREDICTION_THRESHOLD", "PREDICTION_THRESHOLD"), 0.70
    )
    prediction_w_task: float = _env_float(("CMMU_PREDICTION_W_TASK",), 1.5)
    prediction_w_subgoal: float = _env_float(("CMMU_PREDICTION_W_SUBGOAL",), 1.2)
    prediction_w_graph: float = _env_float(("CMMU_PREDICTION_W_GRAPH",), 0.8)
    prediction_w_coaccess: float = _env_float(("CMMU_PREDICTION_W_COACCESS",), 0.8)
    prediction_w_recent: float = _env_float(("CMMU_PREDICTION_W_RECENT",), 0.4)
    prediction_w_intent: float = _env_float(("CMMU_PREDICTION_W_INTENT",), 0.6)
    prediction_top_k: int = _env_int(("CMMU_PREDICTION_TOP_K",), 8)
    prefetch_timeout_seconds: float = _env_float(("CMMU_PREFETCH_TIMEOUT_SECONDS",), 10.0)
    prefetch_queue_size: int = _env_int(("CMMU_PREFETCH_QUEUE_SIZE",), 32)
    prediction_ttl_seconds: float = _env_float(("CMMU_PREDICTION_TTL_SECONDS",), 30.0)

    enable_page_graph: bool = _env_bool(("CMMU_ENABLE_PAGE_GRAPH", "ENABLE_PAGE_GRAPH"), True)
    enable_coaccess_learning: bool = _env_bool(
        ("CMMU_ENABLE_COACCESS_LEARNING", "ENABLE_COACCESS_LEARNING"), True
    )
    enable_attention_observer: bool = _env_bool(
        ("CMMU_ENABLE_ATTENTION_OBSERVER", "ENABLE_ATTENTION_OBSERVER"), False
    )
    enable_hybrid_retrieval: bool = _env_bool(
        ("CMMU_ENABLE_HYBRID_RETRIEVAL", "ENABLE_HYBRID_RETRIEVAL"), True
    )
    enable_cross_encoder: bool = _env_bool(
        ("CMMU_ENABLE_CROSS_ENCODER", "ENABLE_CROSS_ENCODER"), False
    )
    enable_adaptive_cache: bool = _env_bool(
        ("CMMU_ENABLE_ADAPTIVE_CACHE", "ENABLE_ADAPTIVE_CACHE"), True
    )
    enable_memory_events: bool = _env_bool(
        ("CMMU_ENABLE_MEMORY_EVENTS", "ENABLE_MEMORY_EVENTS"), True
    )
    source_grounded_answers: bool = _env_bool(("CMMU_SOURCE_GROUNDED_ANSWERS",), False)

    coaccess_min_observations: int = _env_int(("CMMU_COACCESS_MIN_OBSERVATIONS",), 2)
    cache_protected_min_accesses: int = _env_int(("CMMU_CACHE_PROTECTED_MIN_ACCESSES",), 2)
    speculation_cooldown_seconds: float = _env_float(("CMMU_SPECULATION_COOLDOWN_SECONDS",), 10.0)
    thrashing_window: int = _env_int(("CMMU_THRASHING_WINDOW",), 20)
    thrashing_cycle_threshold: int = _env_int(("CMMU_THRASHING_CYCLE_THRESHOLD",), 3)

    attention_layers: str = _env_str(("CMMU_ATTENTION_LAYERS",), "all")
    attention_heads: str = _env_str(("CMMU_ATTENTION_HEADS",), "all")

    # --- v0.3 execution-aware KV cache virtualization ----------------------
    kv_cache_enabled: bool = _env_bool(("CMMU_KV_CACHE_ENABLED", "KV_CACHE_ENABLED"), True)
    kv_runtime: str = _env_str(("CMMU_KV_RUNTIME", "KV_RUNTIME"), "mock")
    kv_cpu_offload_enabled: bool = _env_bool(
        ("CMMU_KV_CPU_OFFLOAD_ENABLED", "KV_CPU_OFFLOAD_ENABLED"), True
    )
    kv_nvme_offload_enabled: bool = _env_bool(
        ("CMMU_KV_NVME_OFFLOAD_ENABLED", "KV_NVME_OFFLOAD_ENABLED"), False
    )
    kv_cpu_cache_bytes: int = _env_int(("CMMU_KV_CPU_CACHE_BYTES", "KV_CPU_CACHE_BYTES"), 1_073_741_824)
    kv_nvme_cache_bytes: int = _env_int(
        ("CMMU_KV_NVME_CACHE_BYTES", "KV_NVME_CACHE_BYTES"), 10_737_418_240
    )
    kv_gpu_cache_bytes: int | None = None  # never invented; set from runtime or explicit override
    kv_prefetch_enabled: bool = _env_bool(
        ("CMMU_KV_PREFETCH_ENABLED", "KV_PREFETCH_ENABLED"), True
    )
    kv_prefetch_mode: str = _env_str(("CMMU_KV_PREFETCH_MODE", "KV_PREFETCH_MODE"), "conservative")
    kv_max_concurrent_transfers: int = _env_int(
        ("CMMU_KV_MAX_CONCURRENT_TRANSFERS", "KV_MAX_CONCURRENT_TRANSFERS"), 2
    )
    kv_integrity_checks: bool = _env_bool(
        ("CMMU_KV_INTEGRITY_CHECKS", "KV_INTEGRITY_CHECKS"), True
    )
    kv_require_exact_compatibility: bool = _env_bool(
        ("CMMU_KV_REQUIRE_EXACT_COMPATIBILITY", "KV_REQUIRE_EXACT_COMPATIBILITY"), True
    )
    kv_cache_namespace: str = _env_str(("CMMU_KV_CACHE_NAMESPACE", "KV_CACHE_NAMESPACE"), "default")
    kv_cache_retention_hours: float = _env_float(
        ("CMMU_KV_CACHE_RETENTION_HOURS", "KV_CACHE_RETENTION_HOURS"), 24.0
    )
    kv_allow_cross_session_reuse: bool = _env_bool(
        ("CMMU_KV_ALLOW_CROSS_SESSION_REUSE", "KV_ALLOW_CROSS_SESSION_REUSE"), False
    )
    kv_experimental_position_transforms: bool = _env_bool(
        ("CMMU_KV_EXPERIMENTAL_POSITION_TRANSFORMS", "KV_EXPERIMENTAL_POSITION_TRANSFORMS"),
        False,
    )
    kv_nvme_path: Path = Path(
        _env_str(("CMMU_KV_NVME_PATH",), str(_ROOT / "data" / "kv_cache"))
    )
    transformers_model: str = _env_str(
        ("CMMU_TRANSFORMERS_MODEL",), "sshleifer/tiny-gpt2"
    )
    consolidation_model: str = _env_str(
        ("CMMU_CONSOLIDATION_MODEL",), "google/flan-t5-small"
    )

    # --- v0.4 governed cognitive memory -----------------------------------
    enable_episodic_memory: bool = _env_bool(
        ("CMMU_ENABLE_EPISODIC_MEMORY", "ENABLE_EPISODIC_MEMORY"), True
    )
    enable_semantic_memory: bool = _env_bool(
        ("CMMU_ENABLE_SEMANTIC_MEMORY", "ENABLE_SEMANTIC_MEMORY"), True
    )
    enable_procedural_memory: bool = _env_bool(
        ("CMMU_ENABLE_PROCEDURAL_MEMORY", "ENABLE_PROCEDURAL_MEMORY"), True
    )
    enable_event_ledger: bool = _env_bool(
        ("CMMU_ENABLE_EVENT_LEDGER", "ENABLE_EVENT_LEDGER"), True
    )
    enable_consolidation: bool = _env_bool(
        ("CMMU_ENABLE_CONSOLIDATION", "ENABLE_CONSOLIDATION"), True
    )
    enable_memory_governance: bool = _env_bool(
        ("CMMU_ENABLE_MEMORY_GOVERNANCE", "ENABLE_MEMORY_GOVERNANCE"), True
    )
    enable_conflict_resolution: bool = _env_bool(
        ("CMMU_ENABLE_CONFLICT_RESOLUTION", "ENABLE_CONFLICT_RESOLUTION"), True
    )
    enable_selective_forgetting: bool = _env_bool(
        ("CMMU_ENABLE_SELECTIVE_FORGETTING", "ENABLE_SELECTIVE_FORGETTING"), True
    )
    enable_memory_lineage: bool = _env_bool(
        ("CMMU_ENABLE_MEMORY_LINEAGE", "ENABLE_MEMORY_LINEAGE"), True
    )
    enable_memory_snapshots: bool = _env_bool(
        ("CMMU_ENABLE_MEMORY_SNAPSHOTS", "ENABLE_MEMORY_SNAPSHOTS"), True
    )
    enable_cross_session_memory: bool = _env_bool(
        ("CMMU_ENABLE_CROSS_SESSION_MEMORY", "ENABLE_CROSS_SESSION_MEMORY"), True
    )
    enable_multi_agent_memory: bool = _env_bool(
        ("CMMU_ENABLE_MULTI_AGENT_MEMORY", "ENABLE_MULTI_AGENT_MEMORY"), False
    )
    consolidation_mode: str = _env_str(
        ("CMMU_CONSOLIDATION_MODE", "CONSOLIDATION_MODE"), "hybrid"
    )
    consolidation_on_task_completion: bool = _env_bool(
        ("CMMU_CONSOLIDATION_ON_TASK_COMPLETION", "CONSOLIDATION_ON_TASK_COMPLETION"), True
    )
    consolidation_on_recurrence: bool = _env_bool(
        ("CMMU_CONSOLIDATION_ON_RECURRENCE", "CONSOLIDATION_ON_RECURRENCE"), True
    )
    memory_require_provenance: bool = _env_bool(
        ("CMMU_MEMORY_REQUIRE_PROVENANCE", "MEMORY_REQUIRE_PROVENANCE"), True
    )
    memory_require_approval_for_high_risk: bool = _env_bool(
        ("CMMU_MEMORY_REQUIRE_APPROVAL_FOR_HIGH_RISK", "MEMORY_REQUIRE_APPROVAL_FOR_HIGH_RISK"),
        True,
    )
    memory_default_scope: str = _env_str(
        ("CMMU_MEMORY_DEFAULT_SCOPE", "MEMORY_DEFAULT_SCOPE"), "session"
    )
    memory_private_by_default: bool = _env_bool(
        ("CMMU_MEMORY_PRIVATE_BY_DEFAULT", "MEMORY_PRIVATE_BY_DEFAULT"), True
    )
    memory_auto_delete_expired: bool = _env_bool(
        ("CMMU_MEMORY_AUTO_DELETE_EXPIRED", "MEMORY_AUTO_DELETE_EXPIRED"), False
    )
    memory_rollback_enabled: bool = _env_bool(
        ("CMMU_MEMORY_ROLLBACK_ENABLED", "MEMORY_ROLLBACK_ENABLED"), True
    )
    enable_llm_consolidation: bool = _env_bool(
        ("CMMU_ENABLE_LLM_CONSOLIDATION", "ENABLE_LLM_CONSOLIDATION"), True
    )
    use_public_benchmarks: bool = _env_bool(
        ("CMMU_USE_PUBLIC_BENCHMARKS", "USE_PUBLIC_BENCHMARKS"), True
    )
    public_dataset_examples: int = _env_int(
        ("CMMU_PUBLIC_DATASET_EXAMPLES", "PUBLIC_DATASET_EXAMPLES"), 5
    )

    # --- v0.6 multimodal temporal memory ----------------------------------
    enable_multimodal_memory: bool = _env_bool(
        ("CMMU_ENABLE_MULTIMODAL_MEMORY", "ENABLE_MULTIMODAL_MEMORY"), True
    )
    enable_image_memory: bool = _env_bool(
        ("CMMU_ENABLE_IMAGE_MEMORY", "ENABLE_IMAGE_MEMORY"), True
    )
    enable_audio_memory: bool = _env_bool(
        ("CMMU_ENABLE_AUDIO_MEMORY", "ENABLE_AUDIO_MEMORY"), True
    )
    enable_video_memory: bool = _env_bool(
        ("CMMU_ENABLE_VIDEO_MEMORY", "ENABLE_VIDEO_MEMORY"), True
    )
    enable_document_memory: bool = _env_bool(
        ("CMMU_ENABLE_DOCUMENT_MEMORY", "ENABLE_DOCUMENT_MEMORY"), True
    )
    enable_structured_memory: bool = _env_bool(
        ("CMMU_ENABLE_STRUCTURED_MEMORY", "ENABLE_STRUCTURED_MEMORY"), True
    )
    enable_cross_modal_graph: bool = _env_bool(
        ("CMMU_ENABLE_CROSS_MODAL_GRAPH", "ENABLE_CROSS_MODAL_GRAPH"), True
    )
    enable_temporal_memory: bool = _env_bool(
        ("CMMU_ENABLE_TEMPORAL_MEMORY", "ENABLE_TEMPORAL_MEMORY"), True
    )
    enable_evidence_fusion: bool = _env_bool(
        ("CMMU_ENABLE_EVIDENCE_FUSION", "ENABLE_EVIDENCE_FUSION"), True
    )
    enable_image_embeddings: bool = _env_bool(
        ("CMMU_ENABLE_IMAGE_EMBEDDINGS", "ENABLE_IMAGE_EMBEDDINGS"), True
    )
    enable_audio_embeddings: bool = _env_bool(
        ("CMMU_ENABLE_AUDIO_EMBEDDINGS", "ENABLE_AUDIO_EMBEDDINGS"), True
    )
    enable_video_embeddings: bool = _env_bool(
        ("CMMU_ENABLE_VIDEO_EMBEDDINGS", "ENABLE_VIDEO_EMBEDDINGS"), True
    )
    enable_ocr: bool = _env_bool(("CMMU_ENABLE_OCR", "ENABLE_OCR"), True)
    enable_audio_transcription: bool = _env_bool(
        ("CMMU_ENABLE_AUDIO_TRANSCRIPTION", "ENABLE_AUDIO_TRANSCRIPTION"), True
    )
    enable_video_frame_extraction: bool = _env_bool(
        ("CMMU_ENABLE_VIDEO_FRAME_EXTRACTION", "ENABLE_VIDEO_FRAME_EXTRACTION"), True
    )
    enable_multimodal_prefetch: bool = _env_bool(
        ("CMMU_ENABLE_MULTIMODAL_PREFETCH", "ENABLE_MULTIMODAL_PREFETCH"), True
    )
    max_image_size_mb: int = _env_int(("CMMU_MAX_IMAGE_SIZE_MB", "MAX_IMAGE_SIZE_MB"), 20)
    max_audio_size_mb: int = _env_int(("CMMU_MAX_AUDIO_SIZE_MB", "MAX_AUDIO_SIZE_MB"), 100)
    max_video_size_mb: int = _env_int(("CMMU_MAX_VIDEO_SIZE_MB", "MAX_VIDEO_SIZE_MB"), 500)
    max_video_frames_per_ingest: int = _env_int(("CMMU_MAX_VIDEO_FRAMES_PER_INGEST",), 16)
    max_audio_segment_seconds: int = _env_int(("CMMU_MAX_AUDIO_SEGMENT_SECONDS",), 30)
    media_storage_quota_gb: int = _env_int(("CMMU_MEDIA_STORAGE_QUOTA_GB",), 5)
    media_default_retention_policy: str = _env_str(
        ("CMMU_MEDIA_DEFAULT_RETENTION_POLICY", "MEDIA_DEFAULT_RETENTION_POLICY"), "inherit"
    )
    multimodal_retrieval_mode: str = _env_str(
        ("CMMU_MULTIMODAL_RETRIEVAL_MODE", "MULTIMODAL_RETRIEVAL_MODE"), "hybrid"
    )
    media_storage_path: Path = Path(
        _env_str(("CMMU_MEDIA_STORAGE_PATH",), str(_ROOT / "data" / "media"))
    )

    # --- v0.7 adaptive optimization ---------------------------------------
    enable_adaptive_optimization: bool = _env_bool(
        ("CMMU_ENABLE_ADAPTIVE_OPTIMIZATION", "ENABLE_ADAPTIVE_OPTIMIZATION"), True
    )
    adaptive_policy: str = _env_str(("CMMU_ADAPTIVE_POLICY", "ADAPTIVE_POLICY"), "hybrid")
    telemetry_retention_days: int = _env_int(("CMMU_TELEMETRY_RETENTION_DAYS",), 30)
    feedback_learning_rate: float = _env_float(("CMMU_FEEDBACK_LEARNING_RATE",), 0.02)
    retrieval_adaptation_enabled: bool = _env_bool(("CMMU_RETRIEVAL_ADAPTATION",), True)
    predictive_adaptation_enabled: bool = _env_bool(("CMMU_PREDICTIVE_ADAPTATION",), True)
    cache_adaptation_enabled: bool = _env_bool(("CMMU_CACHE_ADAPTATION",), True)
    scheduler_enabled: bool = _env_bool(("CMMU_SCHEDULER_ENABLED",), True)
    max_concurrent_sessions: int = _env_int(("CMMU_MAX_CONCURRENT_SESSIONS",), 4)
    cpu_memory_budget_bytes: int = _env_int(
        ("CMMU_CPU_MEMORY_BUDGET_BYTES",), 1_073_741_824
    )
    storage_budget_bytes: int = _env_int(
        ("CMMU_STORAGE_BUDGET_BYTES",), 10_737_418_240
    )
    telemetry_max_events: int = _env_int(("CMMU_TELEMETRY_MAX_EVENTS",), 10000)

    # --- v0.8 distributed memory fabric -----------------------------------
    enable_distributed_memory: bool = _env_bool(
        ("CMMU_ENABLE_DISTRIBUTED_MEMORY", "ENABLE_DISTRIBUTED_MEMORY"), True
    )
    distributed_default_scope: str = _env_str(
        ("CMMU_DISTRIBUTED_DEFAULT_SCOPE",), "private_agent"
    )
    distributed_sync_retries: int = _env_int(("CMMU_DISTRIBUTED_SYNC_RETRIES",), 3)
    distributed_sync_timeout_ms: float = _env_float(
        ("CMMU_DISTRIBUTED_SYNC_TIMEOUT_MS",), 500.0
    )
    distributed_retrieval_strategy: str = _env_str(
        ("CMMU_DISTRIBUTED_RETRIEVAL_STRATEGY",), "hybrid"
    )
    distributed_conflict_policy: str = _env_str(
        ("CMMU_DISTRIBUTED_CONFLICT_POLICY",), "preserve_both"
    )

    # --- v0.9 memory integrity and verification ----------------------------
    enable_memory_verification: bool = _env_bool(
        ("CMMU_ENABLE_MEMORY_VERIFICATION", "ENABLE_MEMORY_VERIFICATION"), True
    )
    trust_retrieval_policy: str = _env_str(
        ("CMMU_TRUST_RETRIEVAL_POLICY",), "balanced"
    )
    verification_strategies: str = _env_str(
        ("CMMU_VERIFICATION_STRATEGIES",),
        "exact_source,structured,semantic,rule_based",
    )
    default_memory_ttl_hours: float = _env_float(("CMMU_DEFAULT_MEMORY_TTL_HOURS",), 720.0)
    revalidation_interval_hours: float = _env_float(
        ("CMMU_REVALIDATION_INTERVAL_HOURS",), 168.0
    )
    max_verifications_per_batch: int = _env_int(("CMMU_MAX_VERIFICATIONS_PER_BATCH",), 20)
    verification_timeout_ms: float = _env_float(("CMMU_VERIFICATION_TIMEOUT_MS",), 250.0)
    allow_llm_verification: bool = _env_bool(("CMMU_ALLOW_LLM_VERIFICATION",), False)

    def __post_init__(self) -> None:
        if self.prefetch_mode not in _VALID_MODES:
            raise ValueError(
                f"Invalid prefetch_mode {self.prefetch_mode!r}; expected one of {sorted(_VALID_MODES)}"
            )
        if not 0.0 <= self.prediction_threshold <= 1.0:
            raise ValueError("prediction_threshold must be in [0, 1]")
        numeric_positive = {
            "max_l1_tokens": self.max_l1_tokens,
            "page_size": self.page_size,
            "max_active_page_slots": self.max_active_page_slots,
            "max_l2_pages": self.max_l2_pages,
            "max_prefetch_pages": self.max_prefetch_pages,
            "max_speculative_l1_tokens": self.max_speculative_l1_tokens,
            "prefetch_queue_size": self.prefetch_queue_size,
            "coaccess_min_observations": self.coaccess_min_observations,
            "thrashing_window": self.thrashing_window,
        }
        for name, value in numeric_positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        for name in (
            "prediction_w_task", "prediction_w_subgoal", "prediction_w_graph",
            "prediction_w_coaccess", "prediction_w_recent", "prediction_w_intent",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.kv_runtime not in {"mock", "transformers", "vllm", "lmcache"}:
            raise ValueError(f"Invalid kv_runtime: {self.kv_runtime}")
        if self.kv_prefetch_mode not in _VALID_MODES:
            raise ValueError(f"Invalid kv_prefetch_mode: {self.kv_prefetch_mode}")
        for name in (
            "kv_cpu_cache_bytes", "kv_nvme_cache_bytes", "kv_max_concurrent_transfers",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.kv_gpu_cache_bytes is not None and self.kv_gpu_cache_bytes <= 0:
            raise ValueError("kv_gpu_cache_bytes must be positive when set")
        if self.kv_cache_retention_hours <= 0:
            raise ValueError("kv_cache_retention_hours must be positive")
        if self.consolidation_mode not in {
            "immediate", "deferred", "recurrence", "hybrid"
        }:
            raise ValueError(f"Invalid consolidation_mode: {self.consolidation_mode}")
        if self.public_dataset_examples <= 0:
            raise ValueError("public_dataset_examples must be positive")
        for name in (
            "max_image_size_mb", "max_audio_size_mb", "max_video_size_mb",
            "max_video_frames_per_ingest", "max_audio_segment_seconds",
            "media_storage_quota_gb",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.multimodal_retrieval_mode not in {"hybrid", "lexical", "vector"}:
            raise ValueError(f"Invalid multimodal_retrieval_mode: {self.multimodal_retrieval_mode}")
        if self.media_default_retention_policy not in {"inherit", "session", "short", "long"}:
            raise ValueError("Invalid media_default_retention_policy")
        if self.adaptive_policy not in {
            "static", "lru", "lfu", "cost_aware", "task_aware", "hybrid", "v06", "adaptive"
        }:
            raise ValueError(f"Invalid adaptive_policy: {self.adaptive_policy}")
        for name in (
            "telemetry_retention_days", "max_concurrent_sessions",
            "cpu_memory_budget_bytes", "storage_budget_bytes", "telemetry_max_events",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0 <= self.feedback_learning_rate <= 1:
            raise ValueError("feedback_learning_rate must be in [0, 1]")
        if self.distributed_sync_retries <= 0 or self.distributed_sync_timeout_ms <= 0:
            raise ValueError("distributed sync retries and timeout must be positive")
        if self.distributed_default_scope not in {
            "private_agent", "team_shared", "project_shared", "task_specific"
        }:
            raise ValueError("Invalid distributed_default_scope")
        if self.distributed_retrieval_strategy not in {
            "local_only", "shared", "selected_agent", "multi_namespace", "hybrid"
        }:
            raise ValueError("Invalid distributed_retrieval_strategy")
        if self.distributed_conflict_policy not in {
            "latest_verified", "source_authority", "evidence_strength",
            "human_approval", "preserve_both",
        }:
            raise ValueError("Invalid distributed_conflict_policy")
        if self.trust_retrieval_policy not in {"strict", "balanced", "exploratory"}:
            raise ValueError("Invalid trust_retrieval_policy")
        for name in (
            "default_memory_ttl_hours", "revalidation_interval_hours",
            "max_verifications_per_batch", "verification_timeout_ms",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        valid_strategies = {
            "exact_source", "structured", "semantic", "rule_based", "llm_assisted"
        }
        if not set(
            s.strip() for s in self.verification_strategies.split(",") if s.strip()
        ) <= valid_strategies:
            raise ValueError("Invalid verification strategy")
        if self.memory_default_scope == "session":
            self.memory_default_scope = "private_session"
        if self.memory_default_scope not in {
            "private_session", "user_private", "project_shared", "agent_private",
            "agent_group", "tenant_shared", "global_system",
        }:
            raise ValueError(f"Invalid memory_default_scope: {self.memory_default_scope}")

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
