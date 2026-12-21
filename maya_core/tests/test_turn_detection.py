"""
test_turn_detection.py — Smart Turn end-of-turn detection.

Covers the service (window prep, factory, fake ONNX session), the gate state
machine (complete / pause / resume / timeout / error), and the WebSocket
wiring: a pause the detector calls "not done" must not start a turn, and the
speech after it must join the same utterance.
"""

import itertools
import json
import os
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pytest

from src.services.turn_service import (
    SMART_TURN_SAMPLES,
    MockTurnDetector,
    SmartTurnService,
    create_turn_detector,
    prepare_window,
)
from src.timing import TurnLog
from src.turn_gate import EndOfTurnGate
from tests.conftest import pcm_bytes

CHUNK_S = 512 / 16000
REAL_MODEL = Path(__file__).resolve().parents[2] / "models" / "smart-turn-v3.2-cpu.onnx"


class _InlineExecutor:
    """Runs submitted work immediately (deterministic tests)."""

    def submit(self, fn, *args):
        f: Future = Future()
        try:
            f.set_result(fn(*args))
        except Exception as exc:  # noqa: BLE001 — handed to the Future like a real executor
            f.set_exception(exc)
        return f


class _NeverExecutor:
    """Work never finishes (detector slower than the pause)."""

    def submit(self, fn, *args):
        return Future()


def _chunks(n: int) -> list[np.ndarray]:
    return [np.full(512, 0.1, dtype=np.float32) for _ in range(n)]


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------

class TestPrepareWindow:
    def test_short_audio_is_left_padded_and_normalised(self):
        x = prepare_window(np.ones(16000, dtype=np.float32))
        assert x.shape == (SMART_TURN_SAMPLES,) and x.dtype == np.float32
        assert x.mean() == pytest.approx(0.0, abs=1e-4)
        assert x.std() == pytest.approx(1.0, abs=1e-3)
        assert x[0] < 0 < x[-1]  # zeros at the start, speech at the end

    def test_long_audio_keeps_the_last_8_seconds(self):
        audio = np.concatenate([np.zeros(16000 * 5), np.ones(SMART_TURN_SAMPLES)]).astype(np.float32)
        x = prepare_window(audio)
        assert x.shape == (SMART_TURN_SAMPLES,)
        assert np.allclose(x, x[0])  # only the constant tail remains

    def test_empty_audio_raises(self):
        with pytest.raises(ValueError):
            prepare_window(np.zeros(0, dtype=np.float32))


class TestSmartTurnService:
    def test_load_missing_model_raises(self, tmp_path):
        svc = SmartTurnService(str(tmp_path / "missing.onnx"))
        with pytest.raises(FileNotFoundError):
            svc.load()
        assert not svc.is_loaded

    def test_predict_feeds_80x800_features_and_clips(self):
        class _Session:
            def __init__(self):
                self.shapes = []

            def run(self, _out, feeds):
                self.shapes.append(feeds["input_features"].shape)
                return [np.array([[1.7]], dtype=np.float32)]

        svc = SmartTurnService("unused.onnx")
        session = _Session()
        svc._session = session
        svc._features = lambda window, padding: np.zeros((80, 801), dtype=np.float32)
        assert svc.predict(np.ones(4000, dtype=np.float32)) == 1.0
        assert session.shapes == [(1, 80, 800)]
        svc.unload()
        assert not svc.is_loaded

    @pytest.mark.skipif(not REAL_MODEL.is_file(), reason="Smart Turn model not downloaded")
    def test_real_model_returns_probability(self):
        import sys  # noqa: PLC0415

        ort = pytest.importorskip("onnxruntime")
        fw = sys.modules.get("faster_whisper")
        if not isinstance(ort, type(os)) or (fw is not None and not hasattr(fw, "__path__")):
            pytest.skip("onnxruntime/faster_whisper are mocked in this run")
        svc = SmartTurnService(str(REAL_MODEL))
        p = svc.predict(np.random.default_rng(0).standard_normal(16000).astype(np.float32) * 0.01)
        assert 0.0 <= p <= 1.0


class TestFactory:
    def test_disabled_returns_none(self, tmp_path):
        assert create_turn_detector(False, str(tmp_path / "x.onnx")) is None

    def test_missing_model_returns_none(self, tmp_path):
        assert create_turn_detector(True, str(tmp_path / "x.onnx")) is None

    def test_present_model_returns_lazy_service(self, tmp_path):
        model = tmp_path / "x.onnx"
        model.write_bytes(b"")
        det = create_turn_detector(True, str(model))
        assert isinstance(det, SmartTurnService) and not det.is_loaded


class TestSilenceSetting:
    def test_shorter_silence_only_when_detector_active(self):
        from src.config import VADConfig  # noqa: PLC0415

        cfg = VADConfig(min_silence_ms_override=None)
        assert cfg.silence_ms(True) == 300
        assert cfg.silence_ms(False) == 500
        assert VADConfig(min_silence_ms_override=650).silence_ms(True) == 650


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------

def _gate(p: float = 0.9, executor=None, hold_s: float = 0.1, detector=None) -> EndOfTurnGate:
    return EndOfTurnGate(detector or MockTurnDetector(p), executor or _InlineExecutor(),
                         threshold=0.5, hold_limit_s=hold_s, chunk_s=CHUNK_S)


class TestEndOfTurnGate:
    def test_complete_commits_on_first_poll(self):
        gate = _gate(0.9)
        speech = _chunks(5)
        gate.begin(speech, end_t=12.5)
        gate.add_silence(_chunks(1)[0])
        commit = gate.poll()
        assert commit.decision == "complete" and commit.probability == pytest.approx(0.9)
        assert len(commit.chunks) == 5  # silence after the end is not part of the turn
        assert commit.end_t == 12.5 and commit.resumes == 0
        assert not gate.held

    def test_pause_holds_until_timeout(self):
        gate = _gate(0.1, hold_s=0.1)  # 0.1 s = 3.1 chunks → commits at the 4th
        gate.begin(_chunks(5))
        for _ in range(3):
            gate.add_silence(_chunks(1)[0])
            assert gate.poll() is None
        gate.add_silence(_chunks(1)[0])
        commit = gate.poll()
        assert commit.decision == "timeout" and commit.probability == pytest.approx(0.1)
        assert commit.wait_ms == pytest.approx(4 * CHUNK_S * 1000)

    def test_pause_times_out_on_wall_clock_when_chunks_stop(self):
        """Live stall (2026-12-21): chunks stopped arriving; the hold must still end."""
        gate = _gate(0.1, hold_s=2.0)
        gate.begin(_chunks(5), end_t=100.0)
        gate.add_silence(_chunks(1)[0])  # one chunk = 32 ms of audio time
        assert gate.poll(now=101.0) is None
        commit = gate.poll(now=102.1)
        assert commit.decision == "timeout"
        assert commit.wait_ms == pytest.approx(2100)

    def test_resume_returns_held_audio_and_pause(self):
        detector = MockTurnDetector(0.1)
        gate = _gate(detector=detector)
        gate.begin(_chunks(5))
        gate.add_silence(_chunks(1)[0])
        gate.add_silence(_chunks(1)[0])
        assert gate.poll() is None
        resumed = gate.resume()
        assert len(resumed) == 7 and not gate.held
        # Next end of speech: detector now says done; the resume is counted.
        detector.probability = 0.95
        gate.begin(resumed + _chunks(3))
        gate.add_silence(_chunks(1)[0])
        commit = gate.poll()
        assert commit.decision == "complete" and commit.resumes == 1 and len(commit.chunks) == 10
        assert detector.calls == 2

    def test_slow_detector_times_out_without_probability(self):
        gate = _gate(executor=_NeverExecutor(), hold_s=0.05)
        gate.begin(_chunks(5))
        gate.add_silence(_chunks(1)[0])
        assert gate.poll() is None
        gate.add_silence(_chunks(1)[0])
        commit = gate.poll()
        assert commit.decision == "timeout" and commit.probability is None and commit.detect_ms is None

    def test_detector_error_commits_immediately(self):
        class _Broken:
            def predict(self, audio):
                raise RuntimeError("boom")

        gate = _gate(detector=_Broken(), hold_s=5.0)
        gate.begin(_chunks(5))
        gate.add_silence(_chunks(1)[0])
        assert gate.poll().decision == "error"

    def test_begin_twice_raises_and_cancel_clears(self):
        gate = _gate(0.1)
        gate.begin(_chunks(3))
        with pytest.raises(RuntimeError):
            gate.begin(_chunks(3))
        gate.cancel()
        assert not gate.held and gate.poll() is None and gate.resume() == []


# ---------------------------------------------------------------------------
# WebSocket wiring
# ---------------------------------------------------------------------------

def _turn_records(path: Path, timeout_s: float = 3.0) -> list[dict]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.exists():
            recs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
            turns = [r for r in recs if r["type"] == "turn"]
            if turns:
                return turns
        time.sleep(0.02)
    raise AssertionError("no turn record written")


def _talk(client, mock_vad, vad_events: list, max_chunks: int = 300) -> list[dict]:
    """Send chunks until Maya replies; VAD reports `vad_events`, then silence."""
    mock_vad.process_chunk.side_effect = itertools.chain(vad_events, itertools.repeat(None))
    chunk = pcm_bytes(np.full(512, 0.1, dtype=np.float32))
    frames: list[dict] = []
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()  # initial status
        for _ in range(max_chunks):
            ws.send_bytes(chunk)
            msg = ws.receive_json()  # one viz frame per chunk, possibly others first
            while msg["type"] != "viz":
                frames.append(msg)
                if msg["type"] == "transcript" and msg["role"] == "maya":
                    return frames
                msg = ws.receive_json()
        for _ in range(50):
            msg = ws.receive_json()
            if msg["type"] != "viz":
                frames.append(msg)
            if msg["type"] == "transcript" and msg["role"] == "maya":
                return frames
    raise AssertionError("Maya never replied")


class TestWebSocketTurnDetection:
    SEGMENT = [{"start": 0.0}, None, None, None, {"end": 0.2}]  # 4 speech chunks

    def _setup(self, monkeypatch, tmp_path, mock_stt_service, mock_llm_service, detector):
        import src.main as main_module  # noqa: PLC0415 — imported after mocks

        log_path = tmp_path / "turns.jsonl"
        monkeypatch.setattr(main_module, "turn_log", TurnLog(log_path))
        monkeypatch.setattr(main_module, "turn_detector", detector)
        sizes: list[int] = []

        def _transcribe(audio, _sr):
            sizes.append(audio.size)
            return "hello there"

        mock_stt_service.transcribe.side_effect = _transcribe
        mock_llm_service.generate_stream.side_effect = lambda *a, **k: iter(["Hi, I am here."])
        return main_module, log_path, sizes

    def test_pause_then_resume_is_one_turn(
        self, test_app, mock_stt_service, mock_llm_service, monkeypatch, tmp_path
    ):
        detector = MockTurnDetector(0.1)  # "still talking" every time
        main_module, log_path, sizes = self._setup(
            monkeypatch, tmp_path, mock_stt_service, mock_llm_service, detector)
        # Max pause 400 ms - VAD silence 300 ms = 0.1 s hold (4 chunks).
        monkeypatch.setattr(main_module.settings.turn, "max_pause_ms", 400)
        client, mock_vad = test_app
        events = self.SEGMENT + [None, None] + self.SEGMENT
        frames = _talk(client, mock_vad, events)

        users = [f for f in frames if f["type"] == "transcript" and f["role"] == "user"]
        assert len(users) == 1 and users[0]["merge"] is False
        # One STT call: 4 speech + 2 pause chunks + 4 speech chunks.
        assert sizes == [10 * 512]
        (rec,) = _turn_records(log_path)
        assert rec["values"]["eot_decision"] == "timeout"
        assert rec["values"]["eot_resumes"] == 1
        assert rec["values"]["eot_prob"] == pytest.approx(0.1)
        assert detector.calls == 2

    def test_complete_turn_replies_without_waiting_for_max_pause(
        self, test_app, mock_stt_service, mock_llm_service, monkeypatch, tmp_path
    ):
        detector = MockTurnDetector(0.9)
        main_module, log_path, sizes = self._setup(
            monkeypatch, tmp_path, mock_stt_service, mock_llm_service, detector)
        monkeypatch.setattr(main_module.settings.turn, "max_pause_ms", 60_000)
        client, mock_vad = test_app
        frames = _talk(client, mock_vad, list(self.SEGMENT))

        assert sizes == [4 * 512]
        assert not [f for f in frames if f["type"] == "error"]
        (rec,) = _turn_records(log_path)
        assert rec["values"]["eot_decision"] == "complete"
        assert rec["values"]["eot_wait_ms"] < 60_000

    def test_held_turn_is_decided_when_mic_audio_stops(
        self, test_app, mock_stt_service, mock_llm_service, monkeypatch, tmp_path
    ):
        """No chunks after the VAD end: the poll timer still ends the hold."""
        detector = MockTurnDetector(0.1)
        main_module, log_path, sizes = self._setup(
            monkeypatch, tmp_path, mock_stt_service, mock_llm_service, detector)
        monkeypatch.setattr(main_module.settings.turn, "max_pause_ms", 400)
        client, mock_vad = test_app
        mock_vad.process_chunk.side_effect = itertools.chain(
            list(self.SEGMENT), itertools.repeat(None))
        chunk = pcm_bytes(np.full(512, 0.1, dtype=np.float32))
        with client.websocket_connect("/ws") as ws:
            ws.receive_json()  # initial status
            for _ in self.SEGMENT:
                ws.send_bytes(chunk)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                msg = ws.receive_json()
                if msg["type"] == "transcript" and msg["role"] == "maya":
                    break
            else:
                raise AssertionError("Maya never replied")
        assert sizes == [4 * 512]
        (rec,) = _turn_records(log_path)
        assert rec["values"]["eot_decision"] == "timeout"
        assert rec["values"]["eot_wait_ms"] >= 100
