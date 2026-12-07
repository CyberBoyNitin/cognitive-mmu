"""Typed errors for the memory management layer."""


class CognitiveMMUError(Exception):
    """Base class for all Cognitive MMU errors."""


class PageNotFoundError(CognitiveMMUError):
    """Requested page id does not exist in the page table / store."""


class InvalidPageIdError(CognitiveMMUError):
    """Requested page id is malformed."""


class ContextBudgetExceeded(CognitiveMMUError):
    """Protected context components cannot fit inside the L1 token budget."""


class MemoryCapacityError(CognitiveMMUError):
    """Pinned/protected memory exceeds the available capacity."""


class PageFaultLimitExceeded(CognitiveMMUError):
    """Inference call exceeded its page-fault budget."""


class DocumentIngestError(CognitiveMMUError):
    """Document could not be read, decoded, or ingested."""


class EmbeddingUnavailable(CognitiveMMUError):
    """Dense embeddings were requested but are unavailable."""


class UntrustedContentError(CognitiveMMUError):
    """Retrieved content attempted to alter protected instructions."""


class CacheCompatibilityError(CognitiveMMUError):
    """KV cache manifest is incompatible with the active runtime."""


class CacheStateError(CognitiveMMUError):
    """Illegal KV cache lifecycle transition or invalid handle."""


class CacheIntegrityError(CognitiveMMUError):
    """KV cache payload or metadata failed integrity verification."""


class CacheCapacityError(CognitiveMMUError):
    """Execution-memory tier has no capacity for the requested cache."""


class BackendUnsupported(CognitiveMMUError):
    """Selected inference backend does not support the requested operation."""


class TransferError(CognitiveMMUError):
    """KV cache transfer failed or was interrupted."""
