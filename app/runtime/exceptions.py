"""Stable public runtime errors."""
from ..core.exceptions import CognitiveMMUError


class RuntimeConfigurationError(CognitiveMMUError):
    pass


class RuntimeNotInitialized(CognitiveMMUError):
    pass


class RuntimeClosed(CognitiveMMUError):
    pass


class NamespaceNotFound(CognitiveMMUError):
    pass
