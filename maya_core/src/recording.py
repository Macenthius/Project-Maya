"""
recording.py — Opt-in recording of the microphone audio the server receives.

Purpose: calibrate the VAD on the real signal. The browser applies echo
cancellation and noise suppression before sending audio, so a recording made
here (after that processing) is exactly what Silero sees. A recording made
with a separate mic tool would not be.

Off by default. Enabled with MAYA_RECORD_INPUT=1 (config.AudioConfig). Files
go to logs/recordings/<session>.wav (git-ignored), 16 kHz mono int16.

PRIVACY: this stores the user's voice. It is local only, never uploaded, and
the server logs a warning at startup while it is enabled.
"""

from __future__ import annotations

import logging
import wave
from pathlib import Path
from typing import BinaryIO

import numpy as np

logger = logging.getLogger(__name__)

_INT16_MAX = 32767  # float [-1, 1] → int16 full scale


class SessionRecorder:
    """Appends incoming float32 chunks to a WAV file. Never raises.

    wave.Wave_write.writeframes() re-patches the header after every write and
    the file is flushed each time (~1 KB per 32 ms chunk), so the file stays
    valid on disk even if the server is killed mid-session.
    """

    def __init__(self, path: Path, sample_rate: int, channels: int = 1) -> None:
        """Open `path` for writing (parent folders are created).

        Args:
            path: Destination .wav file.
            sample_rate: Sample rate of the incoming chunks (16 kHz).
            channels: Channels per frame; chunks are then (n, channels) arrays.
        """
        self.path = path
        self.frames = 0
        self._wav: wave.Wave_write | None = None
        self._file: BinaryIO | None = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Own the file object so it can be flushed (wave does not flush).
            self._file = open(path, "wb")  # noqa: SIM115 — closed in close()
            wav = wave.open(self._file, "wb")
            wav.setnchannels(channels)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            self._wav = wav
            logger.info("Recording session input to %s", path)
        except Exception:
            logger.warning("Could not open input recording %s — not recording.", path, exc_info=True)
            self.close()

    @property
    def active(self) -> bool:
        """True while the file is open and writable."""
        return self._wav is not None

    def write(self, chunk: np.ndarray) -> None:
        """Append one float32 chunk. Disables itself on the first error."""
        if self._wav is None or chunk.size == 0:
            return
        try:
            pcm = (np.clip(chunk, -1.0, 1.0) * _INT16_MAX).astype("<i2")
            self._wav.writeframes(pcm.tobytes())
            self._file.flush()
            self.frames += chunk.shape[0]
        except Exception:
            logger.warning("Input recording failed — stopping it for this session.", exc_info=True)
            self.close()

    def close(self) -> None:
        """Close the file (safe to call more than once)."""
        wav, self._wav = self._wav, None
        file, self._file = self._file, None
        try:
            if wav is not None:
                wav.close()  # writes the final header; leaves our file open
            if file is not None:
                file.close()
        except Exception:
            logger.warning("Could not close input recording %s", self.path, exc_info=True)
