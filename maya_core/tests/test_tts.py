"""
test_tts.py — Unit tests for TTSService.

All tests run WITHOUT kokoro-onnx installed.
kokoro_onnx.Kokoro is fully mocked at module-import time.
"""

import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Mock kokoro_onnx BEFORE importing tts_service
# ---------------------------------------------------------------------------
def _build_mock_kokoro_onnx():
    mock_kokoro_onnx = types.ModuleType("kokoro_onnx")

    # create() returns (samples: ndarray, sample_rate: int)
    mock_kokoro_instance = MagicMock()
    mock_audio = np.sin(np.linspace(0, 2 * np.pi * 440, 24000)).astype(np.float32)  # 1s tone
    mock_kokoro_instance.create.return_value = (mock_audio, 24000)

    mock_kokoro_onnx.Kokoro = MagicMock(return_value=mock_kokoro_instance)
    return mock_kokoro_onnx, mock_kokoro_instance


_mock_kokoro_onnx, _mock_kokoro = _build_mock_kokoro_onnx()
sys.modules.setdefault("kokoro_onnx", _mock_kokoro_onnx)

from src.services.tts_service import TTSService, TTS_OUTPUT_SAMPLE_RATE  # noqa: E402
from src.exceptions import AudioPipelineError, ModelNotLoadedError  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def tts(tmp_path):
    """Fresh TTSService with dummy model file paths."""
    model_file = tmp_path / "kokoro-v1.0.onnx"
    voices_file = tmp_path / "voices-v1.0.bin"
    model_file.write_bytes(b"ONNX")
    voices_file.write_bytes(b"BIN")
    return TTSService(
        model_path=str(model_file),
        voices_path=str(voices_file),
        voice="af_bella",
        speed=0.95,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestTTSServiceLifecycle:
    def test_starts_unloaded(self, tts):
        assert not tts.is_loaded

    def test_load_marks_as_loaded(self, tts):
        tts.load()
        assert tts.is_loaded

    def test_unload_marks_as_not_loaded(self, tts):
        tts.load()
        tts.unload()
        assert not tts.is_loaded

    def test_load_is_idempotent(self, tts):
        tts.load()
        model_before = tts._kokoro
        tts.load()
        assert tts._kokoro is model_before

    def test_load_raises_if_model_missing(self, tmp_path):
        svc = TTSService(
            model_path=str(tmp_path / "missing.onnx"),
            voices_path=str(tmp_path / "missing.bin"),
        )
        with pytest.raises(ModelNotLoadedError):
            svc.load()

    def test_sample_rate_constant(self, tts):
        assert tts.sample_rate == TTS_OUTPUT_SAMPLE_RATE
        assert tts.sample_rate == 24_000


class TestTTSServiceSynthesize:
    def test_synthesize_returns_float32_array(self, tts):
        result = tts.synthesize("Hello, how are you feeling today?")
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float32

    def test_synthesize_returns_nonempty_audio(self, tts):
        result = tts.synthesize("Hello Maya.")
        assert result.size > 0

    def test_synthesize_returns_empty_for_empty_text(self, tts):
        result = tts.synthesize("")
        assert result.size == 0

    def test_synthesize_returns_empty_for_whitespace(self, tts):
        result = tts.synthesize("   ")
        assert result.size == 0

    def test_synthesize_auto_loads_model(self, tts):
        assert not tts.is_loaded
        result = tts.synthesize("Testing auto-load.")
        assert tts.is_loaded
        assert isinstance(result, np.ndarray)

    def test_synthesize_raises_audio_pipeline_error_on_failure(self, tts):
        tts.load()
        tts._kokoro.create.side_effect = RuntimeError("ONNX session error")
        with pytest.raises(AudioPipelineError):
            tts.synthesize("Hello.")

    def test_synthesize_coerces_non_float32_output(self, tts):
        """If kokoro returns non-float32, service should coerce it."""
        tts.load()
        int_audio = np.ones(24000, dtype=np.int16)
        # Reset any side_effect left by test_synthesize_raises_audio_pipeline_error_on_failure.
        # Both tests share the same mock kokoro instance (conftest singleton); side_effect
        # takes precedence over return_value, so it must be cleared explicitly.
        tts._kokoro.create.side_effect = None
        tts._kokoro.create.return_value = (int_audio, 24000)
        result = tts.synthesize("Test coercion.")
        assert result.dtype == np.float32

    def test_synthesize_uses_voice_override_when_provided(self, tts):
        """A voice= kwarg must be forwarded to kokoro.create() instead of self._voice."""
        tts.load()
        tts._kokoro.create.side_effect = None
        tts._kokoro.create.return_value = (np.zeros(24000, dtype=np.float32), 24000)
        tts.synthesize("Hello.", voice="am_adam")
        call_kwargs = tts._kokoro.create.call_args
        # kokoro.create() is called with voice= as a keyword arg
        assert call_kwargs.kwargs.get("voice") == "am_adam"

    def test_synthesize_uses_default_voice_when_no_override(self, tts):
        """Without a voice= kwarg, synthesize() must use the voice from __init__."""
        tts.load()
        tts._kokoro.create.side_effect = None
        tts._kokoro.create.return_value = (np.zeros(24000, dtype=np.float32), 24000)
        tts.synthesize("Hello.")
        call_kwargs = tts._kokoro.create.call_args
        assert call_kwargs.kwargs.get("voice") == "af_bella"
