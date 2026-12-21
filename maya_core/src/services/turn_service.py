"""
turn_service.py — End-of-turn detection: is the user done, or only pausing?

Silero VAD only hears silence; it cannot tell a thinking pause ("so I was
thinking about the trip, ...") from the end of a turn. Smart Turn v3
(Pipecat, BSD-2-Clause, https://github.com/pipecat-ai/smart-turn) is a small
audio model trained on exactly this: given the last <= 8 s of the user's
audio, it returns the probability that the turn is complete, from intonation
and rhythm as well as words.

Model: smart-turn-v3.2-cpu.onnx (8.7 MB), CPU only, 0 VRAM.
Input: Whisper log-mel features of the last 8 s (80 x 800), left-padded with
zeros. Features come from faster-whisper's FeatureExtractor, already installed
for STT. With padding=0 and a zero-mean/unit-variance waveform it matches the
Hugging Face WhisperFeatureExtractor(do_normalize=True) used upstream to
within 1e-6 (checked 2026-12-21), so `transformers` is not needed.
Latency: ~0.2 s per call on the dev laptop CPU (i5-13420H).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)

SMART_TURN_SAMPLE_RATE = 16_000
SMART_TURN_WINDOW_S = 8  # model input: last 8 s of the utterance
SMART_TURN_SAMPLES = SMART_TURN_SAMPLE_RATE * SMART_TURN_WINDOW_S  # 128,000
SMART_TURN_FRAMES = 800  # 8 s / 10 ms hop
_NORM_EPS = 1e-7  # same epsilon as HF zero_mean_unit_var_norm


class TurnDetector(Protocol):
    """Contract for end-of-turn detectors."""

    def predict(self, audio: np.ndarray) -> float:
        """Probability in [0, 1] that the user has finished their turn."""
        ...

    def load(self) -> None:
        """Load the model now (optional warm-up)."""
        ...

    def unload(self) -> None:
        """Release the model."""
        ...


def prepare_window(audio: np.ndarray) -> np.ndarray:
    """Last 8 s of `audio`, left-padded with zeros, normalised (float32).

    Args:
        audio: Float32 mono PCM at 16 kHz.

    Returns:
        128,000 float32 samples with zero mean and unit variance.

    Raises:
        ValueError: If `audio` is empty.
    """
    if audio.size == 0:
        raise ValueError("Cannot run turn detection on empty audio")
    x = np.asarray(audio, dtype=np.float32).reshape(-1)[-SMART_TURN_SAMPLES:]
    if x.size < SMART_TURN_SAMPLES:
        # Upstream pads at the start, so the end of speech is always at the
        # end of the window, where the model was trained to look.
        x = np.pad(x, (SMART_TURN_SAMPLES - x.size, 0))
    x = x.astype(np.float64)
    return ((x - x.mean()) / np.sqrt(x.var() + _NORM_EPS)).astype(np.float32)


class SmartTurnService:
    """Smart Turn v3 ONNX model on CPU. Lazy-loaded, thread-safe."""

    def __init__(self, model_path: str, threads: int = 0) -> None:
        """
        Args:
            model_path: Path to smart-turn-v3.*-cpu.onnx.
            threads: ONNX Runtime intra-op threads; 0 = runtime default.
        """
        self._model_path = model_path
        self._threads = threads
        self._session = None
        self._features = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        """True once the ONNX session exists."""
        return self._session is not None

    def load(self) -> None:
        """Create the ONNX session and feature extractor (CPU, ~9 MB, 0 VRAM).

        Raises:
            FileNotFoundError: If the model file is missing.
        """
        with self._lock:
            if self._session is not None:
                return
            if not os.path.isfile(self._model_path):
                raise FileNotFoundError(f"Smart Turn model not found: {self._model_path}")
            import onnxruntime as ort  # noqa: PLC0415 — keep import cost off module load
            from faster_whisper.feature_extractor import FeatureExtractor  # noqa: PLC0415

            opts = ort.SessionOptions()
            # Same session settings as the upstream reference inference.
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if self._threads > 0:
                opts.intra_op_num_threads = self._threads
            t0 = time.perf_counter()
            self._session = ort.InferenceSession(
                self._model_path, sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._features = FeatureExtractor(chunk_length=SMART_TURN_WINDOW_S)
            logger.info("Smart Turn loaded in %.0f ms (CPU).", (time.perf_counter() - t0) * 1000)

    def predict(self, audio: np.ndarray) -> float:
        """Probability that the turn in `audio` is complete.

        Args:
            audio: The whole utterance so far, float32 mono at 16 kHz.

        Raises:
            ValueError: If `audio` is empty.
            FileNotFoundError: If the model has to be loaded and is missing.
        """
        window = prepare_window(audio)
        self.load()
        with self._lock:
            feats = self._features(window, padding=0)[:, :SMART_TURN_FRAMES]
            feats = np.ascontiguousarray(feats, dtype=np.float32)[np.newaxis]
            out = self._session.run(None, {"input_features": feats})[0]
        return float(np.clip(out.reshape(-1)[0], 0.0, 1.0))

    def unload(self) -> None:
        """Drop the session (frees ~9 MB of RAM)."""
        with self._lock:
            self._session = None
            self._features = None


class MockTurnDetector:
    """Returns a fixed probability. No model, no onnxruntime."""

    def __init__(self, probability: float = 1.0) -> None:
        self.probability = probability
        self.calls = 0

    def predict(self, audio: np.ndarray) -> float:
        """Return the fixed probability (counts calls for tests)."""
        if audio.size == 0:
            raise ValueError("Cannot run turn detection on empty audio")
        self.calls += 1
        return self.probability

    def load(self) -> None:
        """No-op."""

    def unload(self) -> None:
        """No-op."""


def create_turn_detector(enabled: bool, model_path: str, threads: int = 0) -> TurnDetector | None:
    """Build the configured detector, or None when it is off or unavailable.

    A missing model file disables detection with a warning instead of failing
    startup: Maya then ends turns on VAD silence alone, as before.
    """
    if not enabled:
        logger.info("Smart Turn end-of-turn detection: off (MAYA_TURN_DETECTOR=0).")
        return None
    if not os.path.isfile(model_path):
        logger.warning(
            "Smart Turn model missing at %s — end-of-turn detection off. "
            "Run maya_core/scripts/download_model.py to fetch it.", model_path,
        )
        return None
    return SmartTurnService(model_path, threads)
