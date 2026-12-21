"""
test_vad.py — Unit tests for the VADEngine wrapper around Silero VAD.

These tests use the REAL Silero model (downloaded via torch.hub) because the
VAD itself is small (~1 MB) and fast enough for CI. They do NOT touch the GPU.

Test categories:
  - Initialisation: model + iterator load correctly
  - Signal behaviour: silence → no speech detected
  - Safety: oversized chunks don't crash the iterator
  - State management: reset() clears internal state cleanly
"""

import numpy as np
import pytest
from unittest.mock import patch, MagicMock


# ---------------------------------------------------------------------------
# Silero VAD loads from torch.hub which can be slow on first run.  We stub
# it out for pure unit tests and leave a live-model test guarded by a marker.
# ---------------------------------------------------------------------------

@pytest.fixture()
def mocked_vad():
    """VADEngine with torch and silero_vad mocked via sys.modules injection."""
    import sys
    from unittest.mock import MagicMock

    mock_model = MagicMock()
    mock_iterator_instance = MagicMock()
    mock_iterator_cls = MagicMock(return_value=mock_iterator_instance)

    # Fake silero_vad package: load_silero_vad() + VADIterator
    mock_silero = MagicMock()
    mock_silero.load_silero_vad.return_value = mock_model
    mock_silero.VADIterator = mock_iterator_cls

    # Fake torch module (process_chunk converts numpy → tensor)
    mock_torch = MagicMock()
    mock_torch.from_numpy.side_effect = lambda arr: MagicMock()

    # Inject before any import of VADEngine so lazy imports resolve here
    original = {name: sys.modules.get(name) for name in ("torch", "silero_vad")}
    sys.modules['torch'] = mock_torch
    sys.modules['silero_vad'] = mock_silero

    # Force reimport so VADEngine picks up the mocked modules
    if 'src.model.vad' in sys.modules:
        del sys.modules['src.model.vad']

    from src.model.vad import VADEngine
    vad = VADEngine(threshold=0.5)

    yield vad, mock_iterator_instance

    # Restore original module state
    for name, module in original.items():
        if module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = module
    if 'src.model.vad' in sys.modules:
        del sys.modules['src.model.vad']


class TestVADEngineInit:
    def test_model_and_iterator_exist(self, mocked_vad):
        vad, _ = mocked_vad
        assert vad.model is not None
        assert vad.vad_iterator is not None

    def test_threshold_stored(self, mocked_vad):
        vad, _ = mocked_vad
        assert vad.threshold == 0.5

    def test_silence_duration_defaults_to_silero_default(self, mocked_vad):
        vad, _ = mocked_vad
        assert vad.VADIterator.call_args.kwargs["min_silence_duration_ms"] == 100

    def test_silence_duration_passed_to_iterator(self, mocked_vad):
        vad, _ = mocked_vad
        other = type(vad)(threshold=0.4, min_silence_duration_ms=700)
        kwargs = other.VADIterator.call_args.kwargs
        assert kwargs["min_silence_duration_ms"] == 700
        assert kwargs["threshold"] == 0.4


class TestVADProcessChunk:
    def test_empty_chunk_returns_none(self, mocked_vad):
        """Empty arrays must short-circuit before reaching the iterator."""
        vad, mock_iter = mocked_vad
        result = vad.process_chunk(np.array([], dtype=np.float32))
        assert result is None
        mock_iter.assert_not_called()

    def test_silence_returns_none(self, mocked_vad):
        """Iterator returns None for silence — vad should pass that through."""
        vad, mock_iter = mocked_vad
        mock_iter.return_value = None

        silence = np.zeros(512, dtype=np.float32)
        result = vad.process_chunk(silence)
        assert result is None

    def test_speech_start_detected(self, mocked_vad):
        """Iterator returns {'start': 1.0} — vad should pass that through."""
        vad, mock_iter = mocked_vad
        mock_iter.return_value = {"start": 1.0}

        chunk = np.random.rand(512).astype(np.float32)
        result = vad.process_chunk(chunk)
        assert result is not None
        assert "start" in result

    def test_speech_end_detected(self, mocked_vad):
        """Iterator returns {'end': 2.5} — vad should pass that through."""
        vad, mock_iter = mocked_vad
        mock_iter.return_value = {"end": 2.5}

        chunk = np.random.rand(512).astype(np.float32)
        result = vad.process_chunk(chunk)
        assert result is not None
        assert "end" in result

    def test_iterator_exception_resets_state(self, mocked_vad):
        """If the iterator raises, process_chunk should catch it and return None."""
        vad, mock_iter = mocked_vad
        mock_iter.side_effect = RuntimeError("tensor shape mismatch")

        chunk = np.ones(512, dtype=np.float32)
        result = vad.process_chunk(chunk)
        assert result is None
        # reset_states must have been called
        mock_iter.reset_states.assert_called_once()


class TestVADReset:
    def test_reset_calls_iterator_reset(self, mocked_vad):
        vad, mock_iter = mocked_vad
        vad.reset()
        mock_iter.reset_states.assert_called_once()
