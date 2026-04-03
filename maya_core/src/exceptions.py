"""
exceptions.py — Domain-specific exceptions for Maya Core.

All service layers raise these rather than library-specific exceptions.
main.py catches them and sends appropriate WS frames to the frontend.
"""


class MayaError(Exception):
    """Base exception for Maya Core."""


class ModelNotLoadedError(MayaError):
    """Raised when inference is requested but the model is not ready."""


class AudioPipelineError(MayaError):
    """Raised when audio processing (STT/TTS/resampling) fails."""


class VRAMExhaustedError(MayaError):
    """Raised when GPU memory is insufficient for the requested operation."""


class LLMError(MayaError):
    """Raised when the LLM fails to generate a response."""
