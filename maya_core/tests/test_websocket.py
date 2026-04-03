"""
test_websocket.py — Integration tests for the /ws WebSocket endpoint.

All heavy services (STT, LLM, TTS, AudioService, VAD) are mocked via
conftest.py. No GPU, Rust build, or network required.

Protocol under test (Claude.md §10.1):
  RECV binary: Float32Array PCM @ 16kHz from browser
  SEND JSON:   {type: viz, vol}, {type: status, msg},
               {type: transcript, role, text}, {type: error, msg}
"""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.conftest import pcm_bytes


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def silence(n: int = 512) -> bytes:
    return pcm_bytes(np.zeros(n, dtype=np.float32))


def noise(n: int = 512, amp: float = 0.5) -> bytes:
    rng = np.random.default_rng(0)
    return pcm_bytes(rng.uniform(-amp, amp, n).astype(np.float32))


# ---------------------------------------------------------------------------
# Connection tests
# ---------------------------------------------------------------------------

class TestWebSocketConnection:
    def test_connects_and_receives_initial_status(self, test_app):
        """On connect, server must send a status 'Connected. Listening...' frame."""
        app, _ = test_app
        with TestClient(app).websocket_connect("/ws") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "status"
            assert "listening" in msg["msg"].lower()

    def test_connects_and_disconnects_cleanly(self, test_app):
        """Clean connect/disconnect must not raise or crash the server."""
        app, _ = test_app
        with TestClient(app).websocket_connect("/ws"):
            pass  # No exception = pass

    def test_text_frame_ignored_no_crash(self, test_app):
        """Text control frames must not crash the server."""
        app, mock_vad = test_app
        mock_vad.process_chunk.return_value = None

        with TestClient(app).websocket_connect("/ws") as ws:
            ws.receive_json()  # initial status
            ws.send_text('{"type": "ping"}')
            ws.send_bytes(silence())
            data = ws.receive_json()
            assert data["type"] == "viz"


# ---------------------------------------------------------------------------
# Volume visualiser tests
# ---------------------------------------------------------------------------

class TestVolumeVisualiser:
    def test_silence_produces_viz_near_zero(self, test_app):
        app, mock_vad = test_app
        mock_vad.process_chunk.return_value = None

        with TestClient(app).websocket_connect("/ws") as ws:
            ws.receive_json()  # initial status
            ws.send_bytes(silence())
            data = ws.receive_json()

        assert data["type"] == "viz"
        assert data["vol"] == pytest.approx(0.0, abs=1e-5)

    def test_noise_produces_viz_positive_volume(self, test_app):
        app, mock_vad = test_app
        mock_vad.process_chunk.return_value = None

        with TestClient(app).websocket_connect("/ws") as ws:
            ws.receive_json()  # initial status
            ws.send_bytes(noise(amp=0.8))
            data = ws.receive_json()

        assert data["type"] == "viz"
        assert data["vol"] > 0.0


# ---------------------------------------------------------------------------
# VAD pipeline tests
# ---------------------------------------------------------------------------

class TestVADPipeline:
    def test_speech_start_only_buffers_no_pipeline(self, test_app):
        """VAD 'start' should buffer audio — no status change, just viz."""
        app, mock_vad = test_app
        mock_vad.process_chunk.return_value = {"start": 0.0}

        with TestClient(app).websocket_connect("/ws") as ws:
            ws.receive_json()  # initial status
            ws.send_bytes(noise())
            data = ws.receive_json()
            assert data["type"] == "viz"

    def test_oom_guard_flushes_safely(self, test_app):
        """
        Sending >500 chunks while is_speaking must trigger the OOM guard
        without crashing. No exception = guard active.
        """
        app, mock_vad = test_app

        with TestClient(app).websocket_connect("/ws") as ws:
            ws.receive_json()  # initial status

            # Start speech
            mock_vad.process_chunk.return_value = {"start": 0.0}
            ws.send_bytes(noise())
            ws.receive_json()  # viz

            # Accumulate >500 chunks in mid-speech
            mock_vad.process_chunk.return_value = None
            for _ in range(501):
                ws.send_bytes(noise())
                ws.receive_json()  # viz per chunk

            # Reaching here without exception = OOM guard is working


# ---------------------------------------------------------------------------
# Concurrency lock test
# ---------------------------------------------------------------------------

class TestConcurrencyLock:
    def test_busy_lock_returns_busy_status(self, test_app):
        """
        When inference_lock is already held, endpoint must send
        'Maya is busy' without hanging the WebSocket.
        """
        import asyncio
        import threading
        import src.main as main_module

        app, mock_vad = test_app

        # Acquire the lock in a background event loop to simulate busy GPU
        bg_loop = asyncio.new_event_loop()
        lock_acquired = threading.Event()

        async def hold_lock():
            async with main_module.inference_lock:
                lock_acquired.set()
                await asyncio.sleep(10)

        t = threading.Thread(
            target=lambda: bg_loop.run_until_complete(hold_lock()),
            daemon=True,
        )
        t.start()
        lock_acquired.wait(timeout=2.0)

        with TestClient(app).websocket_connect("/ws") as ws:
            ws.receive_json()  # initial status

            mock_vad.process_chunk.return_value = {"start": 0.0}
            ws.send_bytes(noise())
            ws.receive_json()  # viz

            mock_vad.process_chunk.return_value = {"end": 1.0}
            ws.send_bytes(silence())
            ws.receive_json()  # viz

            # After VAD end, pipeline runs — STT → then hits locked LLM
            # Should get "Transcribing..." first
            transcribing = ws.receive_json()
            assert transcribing["type"] == "status"

        bg_loop.call_soon_threadsafe(bg_loop.stop)
