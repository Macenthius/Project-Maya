"""
stt_service.py — Speech-to-Text service wrapping faster-whisper.

Sample rate contract:
  Input:  float32 numpy array at 16,000 Hz (from browser mic via WebSocket)
  Output: str — transcribed English text

VRAM budget: ~500 MB on CUDA (small model, int8_float16); none on CPU (default).

Sequential GPU protocol (CUDA only):
  A GPU-resident STT must be unloaded (unload()) before the LLM runs; main.py
  does this per MAYA_STT_UNLOAD_EACH_TURN. On CPU it can stay loaded.
"""

import gc
import logging

import numpy as np

from src.exceptions import AudioPipelineError, ModelNotLoadedError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
STT_INPUT_SAMPLE_RATE = 16_000  # Must match browser AudioContext rate


class STTService:
    """Wraps faster-whisper WhisperModel for real-time speech-to-text.

    Lazy loading: model is not loaded until first transcribe() call or
    explicit load() call. This avoids VRAM usage at startup.

    Thread safety: NOT thread-safe. Only call from a single thread / executor.
    """

    def __init__(
        self,
        model_size: str = "small",
        compute_type: str = "int8_float16",
        device: str = "cuda",
        beam_size: int = 1,
        language: str = "en",
    ) -> None:
        """Initialise STTService without loading the model.

        Args:
            model_size: Whisper model variant. "small" recommended for RTX 4050.
            compute_type: Quantisation type. "int8_float16" = fast GPU inference.
            device: "cuda" or "cpu".
            beam_size: Beam search width. 1 = fastest, good accuracy for conversation.
            language: ISO language code. "en" skips language detection (faster).
        """
        self._model_size = model_size
        self._compute_type = compute_type
        self._device = device
        self._beam_size = beam_size
        self._language = language
        self._model = None  # Not loaded until needed

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load the Whisper model on the configured device.

        VRAM: ~500 MB on cuda (small, int8_float16); none on cpu (RAM instead).
        Idempotent — safe to call if already loaded.
        """
        if self._model is not None:
            return

        try:
            from faster_whisper import WhisperModel  # noqa: PLC0415 — lazy import

            logger.info(
                "Loading faster-whisper '%s' (compute=%s, device=%s)...",
                self._model_size,
                self._compute_type,
                self._device,
            )
            self._model = WhisperModel(
                self._model_size,
                device=self._device,
                compute_type=self._compute_type,
            )
            logger.info("faster-whisper loaded on %s.", self._device)
        except ImportError as exc:
            raise ModelNotLoadedError(
                "faster-whisper not installed. Run: pip install faster-whisper"
            ) from exc
        except Exception as exc:
            raise ModelNotLoadedError(
                f"Failed to load faster-whisper '{self._model_size}': {exc}"
            ) from exc

    def unload(self) -> None:
        """Unload the model and free its memory (VRAM if it was on cuda).

        main.py calls this before LLM inference when STT may be on the GPU.
        """
        if self._model is not None:
            del self._model
            self._model = None
            try:
                import torch  # noqa: PLC0415
                torch.cuda.empty_cache()
            except ImportError:
                pass
            gc.collect()
            logger.info("STT model unloaded (device=%s).", self._device)

    @property
    def is_loaded(self) -> bool:
        """True if the model is currently in memory."""
        return self._model is not None

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def transcribe(self, audio: np.ndarray, sample_rate: int = STT_INPUT_SAMPLE_RATE) -> str:
        """Transcribe a float32 audio array to text.

        Args:
            audio: float32 PCM in [-1.0, 1.0] at sample_rate Hz.
            sample_rate: Audio sample rate. Must be 16,000 Hz for this service.

        Returns:
            Transcribed text string. Empty string if no speech detected.

        Raises:
            ModelNotLoadedError: If model is not loaded and auto-load fails.
            AudioPipelineError: If transcription fails unexpectedly.
            ValueError: If audio is empty or wrong dtype.
        """
        if audio.size == 0:
            logger.debug("STT received empty audio — returning empty string.")
            return ""

        if audio.dtype != np.float32:
            logger.debug("STT: coercing audio dtype %s → float32", audio.dtype)
            audio = audio.astype(np.float32)

        # Auto-load on first use
        if self._model is None:
            self.load()

        try:
            # faster-whisper accepts a float32 numpy array at 16 kHz directly.
            # No temp-file roundtrip: eliminates NamedTemporaryFile + soundfile.write
            # + disk read on the hot inference path (~50–200 ms saved per utterance).
            segments, info = self._model.transcribe(
                audio,
                beam_size=self._beam_size,
                language=self._language,
                condition_on_previous_text=False,  # Prevents hallucinated context
                vad_filter=False,  # Our VAD engine already handles this upstream
            )
            # segments is a lazy generator — consume it to force transcription
            text = " ".join(seg.text.strip() for seg in segments).strip()

            logger.info(
                "STT transcribed (lang=%s, prob=%.2f): '%s'",
                info.language,
                info.language_probability,
                text[:80],
            )
            return text

        except (ModelNotLoadedError, ValueError):
            raise
        except Exception as exc:
            logger.exception("STT transcription failed")
            raise AudioPipelineError(f"STT transcription error: {exc}") from exc
