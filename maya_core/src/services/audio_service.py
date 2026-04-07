"""
audio_service.py — Output-only audio service for Maya Core.

Updated for Phase 5: Uses write_resampled() / write_numpy() instead of
the old .tolist() + write() pattern, eliminating the Python-list copy overhead.

Architecture:
  Audio INPUT: comes from the browser mic over WebSocket binary frames (main.py).
  Audio OUTPUT: Rust engine resamples Kokoro 24kHz → device rate → speakers.

Protocol (what Python calls on the Rust engine):
  engine.start()                              — open speaker stream
  engine.write_resampled(data_list, 24000)   — resample + play (list path)
  engine.write_numpy(np_array, 24000)        — resample + play (zero-copy)
  engine.device_sample_rate()               — query device Hz
  engine.stop()                              — close stream
"""

import logging
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Attempt to import the compiled Rust extension.
# Falls back to MockAudioEngine if not built yet.
# ---------------------------------------------------------------------------
try:
    import maya_audio  # type: ignore
    _RUST_AUDIO_AVAILABLE = True
except ImportError:
    logger.warning(
        "maya_audio Rust extension not found. "
        "Speaker playback will be silenced. Run `maturin develop` in maya_audio/ to build."
    )
    _RUST_AUDIO_AVAILABLE = False
    maya_audio = None  # type: ignore


# ---------------------------------------------------------------------------
# Protocol: defines the contract both real and mock engines satisfy.
# ---------------------------------------------------------------------------
class AudioEngine(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def write_resampled(self, data: list[float], input_rate: int) -> int: ...
    def write_numpy(self, data: np.ndarray, input_rate: int) -> int: ...
    def clear_buffer(self) -> None: ...
    def device_sample_rate(self) -> int: ...


# ---------------------------------------------------------------------------
# AudioService — unified wrapper around whichever engine is available.
# ---------------------------------------------------------------------------
# Kokoro TTS native output rate — Rust resamples this to device rate
_KOKORO_SAMPLE_RATE: int = 24_000


class AudioService:
    """Output-only audio service. Wraps the Rust AudioEngine or its mock.

    All write methods accept numpy arrays and delegate to the underlying
    Rust engine, which handles resampling (24kHz → device rate).
    """

    def __init__(self) -> None:
        self._running = False

        if _RUST_AUDIO_AVAILABLE:
            self._engine = maya_audio.AudioEngine()
            logger.info("AudioService: using Rust (cpal + rubato) engine.")
        else:
            self._engine = MockAudioEngine()
            logger.info("AudioService: using MockAudioEngine (no speaker output).")

    def start(self) -> None:
        """Open the speaker output stream. Does not open any microphone input."""
        self._engine.start()
        self._running = True
        rate = self._engine.device_sample_rate()
        logger.info("AudioService started. Device sample rate: %d Hz.", rate)

    def stop(self) -> None:
        """Close the speaker output stream."""
        self._engine.stop()
        self._running = False
        logger.info("AudioService stopped.")

    def clear_buffer(self) -> None:
        """Mute and drain the audio ring buffer immediately.

        Sets the mute flag in the Rust engine. The cpal callback will drain
        all buffered samples silently (outputting zeros) until the ring buffer
        is empty, then clear the flag automatically.

        Call this when the user interrupts Maya to stop stale TTS audio from
        continuing to play after the pipeline has halted new generation.
        """
        if not self._running:
            return
        try:
            self._engine.clear_buffer()
        except Exception as exc:
            logger.error("Error clearing audio buffer: %s", exc)

    def write_audio_chunk(self, data: np.ndarray, input_rate: int = _KOKORO_SAMPLE_RATE) -> None:
        """Write a float32 numpy array to the speaker. Rust resamples internally.

        This is the primary audio output path. Called once per TTS sentence chunk.

        Args:
            data: float32 PCM in [-1.0, 1.0] at input_rate Hz.
            input_rate: Source sample rate. Default 24,000 Hz (Kokoro native).
        """
        if not self._running:
            return
        if data.size == 0:
            return

        try:
            if data.dtype != np.float32:
                data = data.astype(np.float32)

            # Zero-copy path: pass numpy array directly if Rust extension is available.
            # Rust reads Python's numpy memory buffer without .tolist() conversion.
            if _RUST_AUDIO_AVAILABLE:
                written = self._engine.write_numpy(data, input_rate)
            else:
                # MockAudioEngine only accepts lists — no zero-copy needed (no-op anyway)
                written = self._engine.write_resampled(data.tolist(), input_rate)

            logger.debug(
                "AudioService: wrote %d samples (input %d Hz → device rate).",
                written if isinstance(written, int) else 0,
                input_rate,
            )
        except Exception as exc:
            logger.error("Error writing audio chunk to speaker: %s", exc, exc_info=True)

    @property
    def device_sample_rate(self) -> int:
        """Return the hardware device's native sample rate."""
        return self._engine.device_sample_rate()


# ---------------------------------------------------------------------------
# MockAudioEngine — silent no-op for environments without the Rust build.
# ---------------------------------------------------------------------------
class MockAudioEngine:
    """Silent no-op engine. Used when maya_audio extension is not compiled."""

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def write_resampled(self, data: list[float], input_rate: int) -> int:
        return len(data)

    def write_numpy(self, data: np.ndarray, input_rate: int) -> int:
        return data.size

    def clear_buffer(self) -> None:
        pass  # No buffer to clear in the mock

    def device_sample_rate(self) -> int:
        # Return a sensible default for tests
        return 48_000
