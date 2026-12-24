"""
test_stt.py — Unit tests for STTService.

All tests run WITHOUT GPU, network, or faster-whisper installed.
faster-whisper.WhisperModel is fully mocked at module-import time.
"""

import sys
import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Mock faster_whisper BEFORE any import of stt_service touches it.
# ---------------------------------------------------------------------------
def _build_mock_faster_whisper():
    """Build a minimal mock of the faster_whisper module."""
    mock_fw = types.ModuleType("faster_whisper")

    # Mock segment namedtuple-like object
    mock_segment = MagicMock()
    mock_segment.text = "Hello, this is a test."
    mock_segment.no_speech_prob = 0.02  # clear speech

    # Mock transcribe info
    mock_info = MagicMock()
    mock_info.language = "en"
    mock_info.language_probability = 0.99

    # Mock WhisperModel class
    mock_model_instance = MagicMock()
    mock_model_instance.transcribe.return_value = ([mock_segment], mock_info)

    mock_fw.WhisperModel = MagicMock(return_value=mock_model_instance)
    return mock_fw, mock_model_instance


_mock_fw, _mock_whisper_model = _build_mock_faster_whisper()
sys.modules.setdefault("faster_whisper", _mock_fw)

# Also mock soundfile (used for temp WAV writes)
_mock_sf = types.ModuleType("soundfile")
_mock_sf.write = MagicMock()
sys.modules.setdefault("soundfile", _mock_sf)

# Now safely import the service
from src.services.stt_service import STTService  # noqa: E402
from src.exceptions import AudioPipelineError, ModelNotLoadedError  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def stt():
    """Fresh STTService for each test."""
    return STTService(model_size="small", compute_type="int8_float16", device="cuda")


@pytest.fixture()
def valid_audio():
    """16kHz float32 audio — 1 second of gentle noise."""
    rng = np.random.default_rng(42)
    return rng.uniform(-0.1, 0.1, size=16000).astype(np.float32)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSTTServiceLifecycle:
    def test_starts_unloaded(self, stt):
        assert not stt.is_loaded

    def test_load_marks_as_loaded(self, stt):
        stt.load()
        assert stt.is_loaded

    def test_unload_marks_as_not_loaded(self, stt):
        stt.load()
        stt.unload()
        assert not stt.is_loaded

    def test_load_is_idempotent(self, stt):
        """Calling load() twice should not raise or re-instantiate the model."""
        stt.load()
        model_before = stt._model
        stt.load()
        assert stt._model is model_before  # Same object, not rebuilt


class TestSTTServiceTranscribe:
    def test_transcribe_returns_text_for_valid_audio(self, stt, valid_audio):
        result = stt.transcribe(valid_audio, sample_rate=16000)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_transcribe_returns_empty_for_empty_audio(self, stt):
        empty = np.array([], dtype=np.float32)
        result = stt.transcribe(empty)
        assert result == ""

    def test_transcribe_coerces_int16_to_float32(self, stt, valid_audio):
        """int16 audio should be silently coerced, not raise."""
        int16_audio = (valid_audio * 32767).astype(np.int16)
        # Should not raise — coercion happens internally
        result = stt.transcribe(int16_audio)
        assert isinstance(result, str)

    def test_transcribe_auto_loads_model(self, stt, valid_audio):
        """transcribe() on an unloaded service should auto-load."""
        assert not stt.is_loaded
        result = stt.transcribe(valid_audio)
        assert stt.is_loaded
        assert isinstance(result, str)

    def test_transcribe_strips_whitespace_from_segments(self, stt, valid_audio):
        """Ensure multi-segment output is joined and stripped correctly."""
        seg1, seg2 = MagicMock(), MagicMock()
        seg1.text = "  Hello  "
        seg2.text = "  world.  "
        seg1.no_speech_prob = seg2.no_speech_prob = 0.02
        info = MagicMock()
        info.language = "en"
        info.language_probability = 0.99
        stt._model = MagicMock()
        stt._model.transcribe.return_value = ([seg1, seg2], info)

        result = stt.transcribe(valid_audio)
        assert result == "Hello world."


def _segments(stt: STTService, *pairs: tuple[str, float]) -> None:
    """Make the mocked model return one segment per (text, no_speech_prob)."""
    segs = []
    for text, no_speech in pairs:
        seg = MagicMock()
        seg.text = text
        seg.no_speech_prob = no_speech
        segs.append(seg)
    info = MagicMock()
    info.language = "en"
    info.language_probability = 0.99
    stt._model = MagicMock()
    stt._model.transcribe.return_value = (segs, info)


class TestSTTNoSpeechFilter:
    """Whisper invents "Thank you." on noise and faint echo; those segments carry
    a raised no_speech_prob (0.56–0.91 offline, 0.28–0.30 in the real room;
    the user's speech 0.00–0.05) and are dropped above 0.2."""

    def test_hallucination_on_noise_is_dropped(self, stt, valid_audio):
        _segments(stt, ("Thank you.", 0.90))
        assert stt.transcribe(valid_audio) == ""

    def test_real_thank_you_is_kept(self, stt, valid_audio):
        _segments(stt, ("Thank you.", 0.04))
        assert stt.transcribe(valid_audio) == "Thank you."

    def test_only_the_noise_segment_is_dropped(self, stt, valid_audio):
        _segments(stt, ("Wait, stop.", 0.04), ("I'll see you guys next time.", 0.75))
        assert stt.transcribe(valid_audio) == "Wait, stop."

    def test_threshold_is_configurable(self, valid_audio):
        lenient = STTService(device="cpu", compute_type="int8", no_speech_max=0.95)
        _segments(lenient, ("Thank you.", 0.90))
        assert lenient.transcribe(valid_audio) == "Thank you."

    def test_score_at_threshold_is_kept(self, stt, valid_audio):
        _segments(stt, ("Yeah.", 0.2))
        assert stt.transcribe(valid_audio) == "Yeah."

    def test_room_echo_thank_you_is_dropped(self, stt, valid_audio):
        """Session cf15979c: an invented "Thank you." scored 0.30 in the real room."""
        _segments(stt, ("Thank you.", 0.30))
        assert stt.transcribe(valid_audio) == ""


class TestSTTServiceErrorHandling:
    def test_transcribe_raises_audio_pipeline_error_on_model_failure(self, stt, valid_audio):
        stt.load()
        stt._model.transcribe.side_effect = RuntimeError("CUDA OOM")

        with pytest.raises(AudioPipelineError):
            stt.transcribe(valid_audio)

    def test_unload_is_safe_when_not_loaded(self, stt):
        """unload() on an already-unloaded service should not raise."""
        assert not stt.is_loaded
        stt.unload()  # Should be a no-op
        assert not stt.is_loaded
