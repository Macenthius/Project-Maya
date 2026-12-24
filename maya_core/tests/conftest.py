"""
conftest.py — Shared pytest fixtures for Maya Core tests.

Engineering contract (Claude.md §4.3):
  - ALL heavy deps mocked before any src.* import occurs
  - lifespan is overridden with a no-op in test_app to prevent it from
    creating real services and overwriting our mocks
  - Each fixture is function-scoped (no cross-test state)
  - No GPU, Rust build, network, or model weights needed to run any test

Why lifespan must be overridden:
  FastAPI's lifespan recreates all service instances and loads models.
  If we don't replace it, our mock injections are silently overwritten.
  Solution: replace app.router.lifespan_context with a no-op generator
  that applies all mocks, then yield.
"""

import os
import sys
import types
from contextlib import asynccontextmanager
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Module-level mock injections.
# These run ONCE when conftest.py is imported (before any test file).
# Order matters: inject before any src.* import.
# ---------------------------------------------------------------------------

# Hermetic config: never read the developer's .env (e.g. tuned VAD values
# written by scripts/vad_harness.py). Must run before src.config is imported.
os.environ["MAYA_ENV_FILE"] = ""


def _inject_mock_torch() -> MagicMock:
    """Minimal torch mock so VAD and service unload() calls resolve safely."""
    if "torch" not in sys.modules:
        m = MagicMock()
        m.from_numpy.side_effect = lambda arr: MagicMock()
        m.cuda.empty_cache = MagicMock()
        m.cuda.memory_allocated.return_value = 0
        sys.modules["torch"] = m
    return sys.modules["torch"]


def _inject_mock_llama_cpp() -> None:
    if "llama_cpp" not in sys.modules:
        m = types.ModuleType("llama_cpp")
        m.Llama = MagicMock(return_value=MagicMock())
        sys.modules["llama_cpp"] = m


def _inject_mock_faster_whisper() -> None:
    if "faster_whisper" not in sys.modules:
        seg = MagicMock()
        seg.text = "mock transcription"
        seg.no_speech_prob = 0.02  # clear speech (STTService drops > 0.2)
        info = MagicMock()
        info.language = "en"
        info.language_probability = 0.99
        mock_model = MagicMock()
        mock_model.transcribe.return_value = ([seg], info)
        m = types.ModuleType("faster_whisper")
        m.WhisperModel = MagicMock(return_value=mock_model)
        sys.modules["faster_whisper"] = m


def _inject_mock_kokoro_onnx() -> None:
    if "kokoro_onnx" not in sys.modules:
        audio = np.zeros(24000, dtype=np.float32)
        mock_kokoro = MagicMock()
        mock_kokoro.create.return_value = (audio, 24000)
        m = types.ModuleType("kokoro_onnx")
        m.Kokoro = MagicMock(return_value=mock_kokoro)
        sys.modules["kokoro_onnx"] = m


def _inject_mock_soundfile() -> None:
    if "soundfile" not in sys.modules:
        m = types.ModuleType("soundfile")
        m.write = MagicMock()
        sys.modules["soundfile"] = m


# Run all injections immediately on conftest import
_inject_mock_torch()
_inject_mock_llama_cpp()
_inject_mock_faster_whisper()
_inject_mock_kokoro_onnx()
_inject_mock_soundfile()


# ---------------------------------------------------------------------------
# Service fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def mock_audio_service():
    """AudioService backed by MockAudioEngine — no Rust build required."""
    from src.services.audio_service import AudioService  # noqa: PLC0415
    with patch("src.services.audio_service._RUST_AUDIO_AVAILABLE", False):
        svc = AudioService()
        svc.start()
        yield svc
        svc.stop()


@pytest.fixture()
def mock_stt_service():
    """STTService stub — returns a canned transcript without GPU."""
    from src.services.stt_service import STTService  # noqa: PLC0415
    svc = MagicMock(spec=STTService)
    svc.is_loaded = True
    svc.transcribe.return_value = "I have been feeling anxious lately."
    svc.unload.return_value = None
    svc.load.return_value = None
    return svc


@pytest.fixture()
def mock_llm_service():
    """LLMService stub — yields two deterministic sentences without GPU."""
    from src.services.llm_service import LLMService  # noqa: PLC0415
    svc = MagicMock(spec=LLMService)
    svc.is_loaded = True
    svc.generate_stream.return_value = iter([
        "Hmm, that sounds really tough.",
        "Can you tell me more about what's been going on?",
    ])
    svc.load.return_value = None
    svc.unload.return_value = None
    return svc


@pytest.fixture()
def mock_tts_service():
    """TTSService stub — returns silent audio without any ONNX model."""
    from src.services.tts_service import TTSService  # noqa: PLC0415
    svc = MagicMock(spec=TTSService)
    svc.is_loaded = True
    svc.sample_rate = 24_000
    svc.synthesize.return_value = np.zeros(2400, dtype=np.float32)
    svc.load.return_value = None
    svc.unload.return_value = None
    return svc


# ---------------------------------------------------------------------------
# test_app fixture — wires mocks into the FastAPI app
# ---------------------------------------------------------------------------

@pytest.fixture()
def test_app(mock_audio_service, mock_stt_service, mock_llm_service, mock_tts_service):
    """
    Yields (TestClient, mock_vad) with all heavy services replaced by mocks.

    The TestClient is entered as a context manager so the mock lifespan runs
    before any WebSocket connection is attempted. Without this, FastAPI's
    lifespan startup never fires and vad_engine_factory is left unbound,
    causing a NameError inside websocket_endpoint.

    Critical: we override app.router.lifespan_context with a no-op that simply
    injects mocks and yields. This prevents the real lifespan from loading
    models and overwriting our injected mocks.
    """
    # Import src.main AFTER all sys.modules mocks have been injected above.
    # This ensures no real library resolves during module-level execution.
    import src.main as main_module  # noqa: PLC0415

    # Build a per-test mock VAD (stateful — must be per-fixture)
    mock_vad = MagicMock()
    mock_vad.process_chunk.return_value = None

    # Build the no-op lifespan that injects our mocks instead of the real ones
    @asynccontextmanager
    async def _mock_lifespan(app):
        # Wire global service references used by the WS handler
        main_module.audio_service = mock_audio_service
        main_module.stt_service = mock_stt_service
        main_module.llm_service = mock_llm_service
        main_module.tts_service = mock_tts_service
        # VAD factory: called once per WS session with threshold= and
        # min_silence_duration_ms= kwargs
        main_module.vad_engine_factory = lambda **_kwargs: mock_vad
        yield
        # Teardown (nothing to actually stop in mock services)

    # Override the app's lifespan BEFORE TestClient enters it
    main_module.app.router.lifespan_context = _mock_lifespan

    # Enter the TestClient as a context manager so lifespan startup runs
    # before any test attempts a WebSocket connection.
    with TestClient(main_module.app) as client:
        yield client, mock_vad


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def pcm_bytes(samples: np.ndarray) -> bytes:
    """Convert float32 numpy array to raw bytes (matches browser Float32Array.buffer)."""
    return samples.astype(np.float32).tobytes()
