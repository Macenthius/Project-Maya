"""
tts_service.py — Text-to-Speech service wrapping kokoro-onnx.

Voice: af_bella — warm, pleasant American female (mid-20s tone).
Output: 24,000 Hz float32 numpy array (Kokoro native rate).

VRAM: 0 — runs entirely on CPU via ONNX Runtime.
The Rust AudioEngine resamples 24kHz → device rate (usually 48kHz).

Model files must be downloaded before use:
  kokoro-v1.0.onnx   → https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0
  voices-v1.0.bin    → same release page
Place both files at the paths configured in config.py (MAYA_TTS_MODEL_PATH, MAYA_TTS_VOICES_PATH).
"""

import logging
import os

import numpy as np

from src.exceptions import AudioPipelineError, ModelNotLoadedError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TTS_OUTPUT_SAMPLE_RATE = 24_000  # Kokoro native output rate — do not change


class TTSService:
    """Wraps kokoro-onnx for CPU-based, real-time TTS synthesis.

    Loaded once at startup and kept in memory for the session lifetime.
    No GPU interaction — safe to keep loaded while LLM runs on GPU.

    Thread safety: NOT thread-safe. Run from a single thread / executor.
    """

    def __init__(
        self,
        model_path: str,
        voices_path: str,
        voice: str = "af_bella",
        speed: float = 0.95,
        lang: str = "en-us",
    ) -> None:
        """Initialise TTSService without loading the model.

        Args:
            model_path: Path to kokoro-v1.0.onnx.
            voices_path: Path to voices-v1.0.bin.
            voice: Voice preset. "af_bella" = warm American female.
            speed: Speech rate. 0.95 = slightly slower than default (more thoughtful).
            lang: Language code. "en-us" for American English.
        """
        self._model_path = model_path
        self._voices_path = voices_path
        self._voice = voice
        self._speed = speed
        self._lang = lang
        self._kokoro = None  # Not loaded until needed

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load the Kokoro ONNX model into memory.

        RAM: ~300 MB (full) or ~80 MB (quantised model variant).
        VRAM: 0 — CPU only.
        Idempotent — safe to call if already loaded.

        Raises:
            ModelNotLoadedError: If model files don't exist or kokoro fails.
        """
        if self._kokoro is not None:
            return

        if not os.path.exists(self._model_path):
            raise ModelNotLoadedError(
                f"Kokoro model not found: {self._model_path}\n"
                "Download from: https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0"
            )
        if not os.path.exists(self._voices_path):
            raise ModelNotLoadedError(
                f"Kokoro voices file not found: {self._voices_path}\n"
                "Download from: https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0"
            )

        try:
            from kokoro_onnx import Kokoro  # noqa: PLC0415 — lazy import

            logger.info("Loading Kokoro TTS from %s (voice=%s)...", self._model_path, self._voice)
            self._kokoro = Kokoro(self._model_path, self._voices_path)
            logger.info("Kokoro TTS loaded. RAM: ~300 MB. VRAM: 0.")
        except ImportError as exc:
            raise ModelNotLoadedError(
                "kokoro-onnx not installed. Run: pip install kokoro-onnx"
            ) from exc
        except Exception as exc:
            raise ModelNotLoadedError(f"Failed to load Kokoro TTS: {exc}") from exc

    def unload(self) -> None:
        """Unload the TTS model (rarely needed — it's CPU-RAM only)."""
        if self._kokoro is not None:
            del self._kokoro
            self._kokoro = None
            logger.info("TTS model unloaded.")

    @property
    def is_loaded(self) -> bool:
        """True if the model is currently in memory."""
        return self._kokoro is not None

    @property
    def sample_rate(self) -> int:
        """Native output sample rate of the Kokoro model."""
        return TTS_OUTPUT_SAMPLE_RATE

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def synthesize(self, text: str, voice: str | None = None) -> np.ndarray:
        """Synthesize text to a float32 audio array.

        Args:
            text: The sentence to speak. Should be plain English with no
                  markdown, bullets, or special characters (these will be
                  spoken literally by the TTS engine).
            voice: Kokoro voice preset to use. If None, uses the voice
                   configured at construction time (self._voice).

        Returns:
            float32 numpy array at TTS_OUTPUT_SAMPLE_RATE (24,000 Hz).
            Empty array if text is empty or synthesis fails.

        Raises:
            ModelNotLoadedError: If model is not loaded and auto-load fails.
            AudioPipelineError: If synthesis fails unexpectedly.
        """
        text = text.strip()
        if not text:
            logger.debug("TTS received empty text — returning empty array.")
            return np.array([], dtype=np.float32)

        # Auto-load on first use
        if self._kokoro is None:
            self.load()

        # Voice override: caller can switch persona per-utterance without
        # reloading the model (all voices are embedded in voices-v1.0.bin).
        active_voice = voice if voice is not None else self._voice

        try:
            # Kokoro.create() returns (samples: ndarray, sample_rate: int)
            samples, sample_rate = self._kokoro.create(
                text,
                voice=active_voice,
                speed=self._speed,
                lang=self._lang,
            )

            # Verify output sample rate matches our contract
            if sample_rate != TTS_OUTPUT_SAMPLE_RATE:
                logger.warning(
                    "Kokoro returned unexpected sample_rate %d (expected %d). "
                    "Rust resampler will use the actual rate.",
                    sample_rate,
                    TTS_OUTPUT_SAMPLE_RATE,
                )

            # Ensure float32
            if samples.dtype != np.float32:
                samples = samples.astype(np.float32)

            logger.debug(
                "TTS synthesized %d samples (%.2fs) for: '%s'",
                len(samples),
                len(samples) / TTS_OUTPUT_SAMPLE_RATE,
                text[:50],
            )
            return samples

        except (ModelNotLoadedError, AudioPipelineError):
            raise
        except Exception as exc:
            logger.exception("TTS synthesis failed for text: '%s'", text[:80])
            raise AudioPipelineError(f"TTS synthesis error: {exc}") from exc



