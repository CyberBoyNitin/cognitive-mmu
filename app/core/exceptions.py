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
