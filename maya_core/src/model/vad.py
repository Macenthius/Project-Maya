"""
vad.py — Silero VAD wrapper for Maya Core.

Model source: the pinned `silero-vad` pip package (requirements.txt), not
torch.hub "master". torch.hub fetched whatever master was on first run and
cached it forever (6.2.1 here), so the model could differ between machines.
v6.3 is a new model: fewer false positives on non-speech, catches short
pauses better, and is "slightly stricter at the same threshold" (release
notes), so thresholds tuned on 6.2 should be re-checked (scripts/vad_harness.py).

WHY lazy torch import:
  torch is a large package tied to a specific CUDA version and Python environment.
  Importing it at module scope breaks test collection in any environment that
  lacks torch (e.g., CI runners, the system Python used for pytest).
  By importing inside __init__, mocking via `patch('src.model.vad.torch')` can
  intercept the import before any real torch code runs.
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)


class VADEngine:
    """
    Thin wrapper around Silero VAD's VADIterator.

    The iterator is stateful — it maintains its own speech/silence window
    across successive `process_chunk` calls, so a single VADEngine instance
    must be used per WebSocket session.
    """

    def __init__(self, threshold: float = 0.5, min_silence_duration_ms: int = 100) -> None:
        """Load Silero VAD and create a streaming iterator.

        Args:
            threshold: Speech probability threshold in [0, 1].
            min_silence_duration_ms: Silence that ends an utterance (Silero
                VADIterator parameter; its default is 100 ms).
        """
        # Lazy import: torch / silero_vad are only resolved when a real
        # VADEngine is instantiated, not when the module is imported. Tests
        # inject fakes into sys.modules before calling VADEngine().
        import silero_vad  # noqa: PLC0415

        self.threshold = threshold
        # One model per session: the iterator keeps recurrent state in it.
        # JIT (torch) model, as before; ~2 MB, loads in milliseconds.
        self.model = silero_vad.load_silero_vad(onnx=False)
        self.VADIterator = silero_vad.VADIterator

        self.model.eval()
        self.vad_iterator = self.VADIterator(
            self.model,
            threshold=threshold,
            min_silence_duration_ms=min_silence_duration_ms,
        )
        logger.info(
            "VAD Engine loaded (threshold=%.2f, end-of-speech silence=%d ms)",
            threshold,
            min_silence_duration_ms,
        )

    def process_chunk(self, audio_chunk: np.ndarray) -> dict | None:
        """
        Process one chunk of float32 audio.

        Returns:
            {'start': float}  — speech onset detected
            {'end':   float}  — speech offset detected
            None              — no state transition
        """
        if len(audio_chunk) == 0:
            return None

        import torch  # noqa: PLC0415

        try:
            audio_tensor = torch.from_numpy(audio_chunk)
            return self.vad_iterator(audio_tensor, return_seconds=True)
        except Exception:
            logger.exception("VAD error on chunk — resetting iterator state")
            self.vad_iterator.reset_states()
            return None

    def reset(self) -> None:
        """Reset the iterator's internal speech/silence state."""
        self.vad_iterator.reset_states()
