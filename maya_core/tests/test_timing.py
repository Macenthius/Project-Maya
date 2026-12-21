"""
test_timing.py — Per-turn timing records (src/timing.py + main.py wiring).

No GPU, NVML, Rust build or models needed. The end-to-end test drives one
mocked turn through the real WebSocket handler and checks the JSON line.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from src.timing import AudibleProbe, TurnLog, TurnTimer, VramReader
from tests.conftest import pcm_bytes


# ---------------------------------------------------------------------------
# TurnTimer
# ---------------------------------------------------------------------------

class TestTurnTimer:
    def test_marks_are_ms_relative_to_speech_end(self):
        timer = TurnTimer("abcd1234", 3)
        timer.mark_at("speech_end", 10.0)
        timer.mark_at("stt_end", 10.25)
        rec = timer.to_record()
        assert rec["type"] == "turn"
        assert rec["turn_id"] == "abcd1234-3"
        assert rec["marks_ms"] == {"speech_end": 0.0, "stt_end": 250.0}

    def test_mark_once_keeps_first_value(self):
        timer = TurnTimer("s", 1)
        timer.mark_at("first_written", 1.0, once=True)
        timer.mark_at("first_written", 2.0, once=True)
        assert timer.get("first_written") == 1.0

    def test_values_and_vram_without_reader(self):
        timer = TurnTimer("s", 1)
        timer.set("audio_s", 1.5)
        timer.vram("lock_acquired")
        rec = timer.to_record()
        assert rec["values"] == {"audio_s": 1.5}
        assert rec["vram_mb"] == {"lock_acquired": None}

    def test_empty_timer_serialises(self):
        rec = TurnTimer("s", 1).to_record()
        assert rec["marks_ms"] == {}
        json.dumps(rec)  # must not raise


# ---------------------------------------------------------------------------
# TurnLog
# ---------------------------------------------------------------------------

class TestTurnLog:
    def test_writes_one_json_line_per_record(self, tmp_path):
        log = TurnLog(tmp_path / "logs" / "turns.jsonl")
        log.write_header({"stt_device": "cpu"})
        log.write(TurnTimer("s", 1).to_record())
        lines = (tmp_path / "logs" / "turns.jsonl").read_text(encoding="utf-8").splitlines()
        assert [json.loads(line)["type"] for line in lines] == ["header", "turn"]

    def test_write_failure_does_not_raise(self, tmp_path):
        # Path is an existing directory → open() fails; the pipeline must continue.
        log = TurnLog(tmp_path)
        log.write({"type": "turn"})

    def test_disabled_log_writes_nothing(self, tmp_path):
        path = tmp_path / "turns.jsonl"
        TurnLog(path, enabled=False).write({"type": "turn"})
        assert not path.exists()


# ---------------------------------------------------------------------------
# VramReader
# ---------------------------------------------------------------------------

class TestVramReader:
    def test_disabled_reader_returns_none(self):
        reader = VramReader(enabled=False)
        assert not reader.available
        assert reader.used_mb() is None
        assert reader.gpu_info()["gpu_name"] is None

    def test_missing_pynvml_returns_none(self, monkeypatch):
        # A None entry in sys.modules makes `import pynvml` raise ImportError.
        monkeypatch.setitem(sys.modules, "pynvml", None)
        reader = VramReader()
        assert not reader.available
        assert reader.used_mb() is None


# ---------------------------------------------------------------------------
# AudibleProbe (Rust "first audible sample" timestamp, with fallback)
# ---------------------------------------------------------------------------

class _FakeRustEngine:
    """Stands in for the rebuilt maya_audio AudioEngine's timing getters."""

    def __init__(self) -> None:
        self.onset_ns: int | None = None
        self.clock_ns = 5_000_000_000

    def arm_audible(self) -> None:
        self.onset_ns = None

    def audible_ns(self) -> int | None:
        return self.onset_ns

    def audio_clock_ns(self) -> int:
        return self.clock_ns


class TestAudibleProbe:
    def test_converts_onset_to_perf_counter_timeline(self):
        probe, engine = AudibleProbe(), _FakeRustEngine()
        seq = probe.arm(engine)
        engine.onset_ns = engine.clock_ns - 250_000_000  # 250 ms ago on the Rust clock
        before = time.perf_counter()
        audible = probe.read(engine, seq)
        assert audible is not None
        assert before - 0.26 < audible < time.perf_counter() - 0.24

    def test_no_onset_yet_returns_none(self):
        probe, engine = AudibleProbe(), _FakeRustEngine()
        assert probe.read(engine, probe.arm(engine)) is None

    def test_rearmed_by_later_turn_returns_none(self):
        probe, engine = AudibleProbe(), _FakeRustEngine()
        first = probe.arm(engine)
        probe.arm(engine)  # next turn armed before the first record was read
        engine.onset_ns = engine.clock_ns
        assert probe.read(engine, first) is None

    def test_old_build_or_mock_engine_falls_back_to_none(self):
        from src.services.audio_service import MockAudioEngine  # noqa: PLC0415

        probe = AudibleProbe()
        for engine in (None, MockAudioEngine(), object()):
            assert probe.arm(engine) is None
            assert probe.read(engine, None) is None

    def test_engine_error_returns_none(self):
        probe, engine = AudibleProbe(), _FakeRustEngine()
        seq = probe.arm(engine)

        def _boom() -> int:
            raise RuntimeError("engine gone")

        engine.audible_ns = _boom
        assert probe.read(engine, seq) is None


# ---------------------------------------------------------------------------
# End-to-end: one mocked turn writes one privacy-safe record
# ---------------------------------------------------------------------------

def _wait_for_lines(path: Path, n: int, timeout_s: float = 3.0) -> list[dict]:
    """Poll the log until it has n lines (the record is written on the audio thread)."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.exists():
            lines = path.read_text(encoding="utf-8").splitlines()
            if len(lines) >= n:
                return [json.loads(line) for line in lines]
        time.sleep(0.02)
    raise AssertionError(f"timing log did not reach {n} line(s) in {timeout_s}s")


class TestTurnRecordEndToEnd:
    @pytest.mark.parametrize("unload_each_turn", [False, True])
    def test_full_turn_writes_record_without_transcript_text(
        self, test_app, mock_stt_service, monkeypatch, tmp_path, unload_each_turn
    ):
        import src.main as main_module  # noqa: PLC0415 — imported after mocks

        client, mock_vad = test_app
        log_path = tmp_path / "turns.jsonl"
        monkeypatch.setattr(main_module, "turn_log", TurnLog(log_path))
        # Step 3: STT unload per turn is a setting (auto keeps a CPU STT loaded).
        monkeypatch.setattr(main_module, "_stt_unload_each_turn", unload_each_turn)

        chunk = pcm_bytes(np.full(512, 0.1, dtype=np.float32))
        with client.websocket_connect("/ws") as ws:
            ws.receive_json()  # initial status
            # start + 3 buffered chunks (>= MIN_SPEECH_BUFFER_CHUNKS) + end.
            # side_effect (not return_value per send): the server reads frames
            # asynchronously, so changing return_value between sends races.
            mock_vad.process_chunk.side_effect = [{"start": 0.0}, None, None, None, {"end": 0.2}]
            for _ in range(5):
                ws.send_bytes(chunk)
            saw_maya = False
            for _ in range(50):
                msg = ws.receive_json()
                if msg["type"] == "transcript" and msg["role"] == "maya":
                    saw_maya = True
                if saw_maya and msg == {"type": "status", "msg": "Listening..."}:
                    break
            assert saw_maya

        (record,) = _wait_for_lines(log_path, 1)
        raw = log_path.read_text(encoding="utf-8")

        # Privacy: neither the user's words nor Maya's reply may appear.
        assert mock_stt_service.transcribe.return_value not in raw
        assert "tough" not in raw  # from the mocked LLM reply

        assert record["values"]["status"] == "ok"
        # Output device fields (mock engine has no name; no switch happened).
        assert record["values"]["audio_device"] == ""
        assert record["values"]["device_switched"] is False
        assert record["values"]["utterance_chunks"] == 4
        assert record["values"]["audio_s"] == round(4 * 512 / 16000, 3)
        assert record["values"]["tts_first_audio_s"] == round(2400 / 24000, 3)
        assert record["values"]["sentences"] == 2
        assert record["values"]["stt_unloaded"] is unload_each_turn
        assert mock_stt_service.unload.called is unload_each_turn

        m = record["marks_ms"]
        unload_marks = ["stt_unload_start", "stt_unload_end"]
        ordered = [
            "speech_end", "lock_acquired", "stt_start", "stt_end",
            *(unload_marks if unload_each_turn else []), "llm_stream_start",
            "first_sentence", "tts_first_start", "tts_first_end",
            "first_enqueued", "first_written", "stream_end",
        ]
        if not unload_each_turn:
            assert not any(name in m for name in unload_marks)
        missing = [name for name in ordered if name not in m]
        assert not missing, f"missing marks: {missing}"
        times = [m[name] for name in ordered if name != "stream_end"]
        assert times == sorted(times), f"marks out of order: {m}"
        # MockAudioEngine has no audible-timestamp API: the mark is simply absent.
        assert "audible" not in m
