"""
test_echo.py — Maya must not hear (or answer) herself.

Covers src/services/echo_service.py (playback reference, mic clock, WebRTC AEC3,
spoken-text overlap) and the WebSocket guards in main.py: barge-in needs
sustained speech while Maya plays, and a transcript of her own words is dropped.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pytest

from src.services.echo_service import (
    FRAME_SAMPLES,
    SAMPLE_RATE,
    PassthroughEchoCanceller,
    PlaybackReference,
    SpokenLog,
    _MicClock,
    create_echo_canceller,
    echo_overlap,
    is_whisper_stock_phrase,
)
from src.timing import TurnLog
from tests.conftest import pcm_bytes

_HAS_LIVEKIT = importlib.util.find_spec("livekit") is not None


# ---------------------------------------------------------------------------
# Playback reference
# ---------------------------------------------------------------------------

class TestPlaybackReference:
    def test_read_returns_audio_at_its_scheduled_time(self):
        ref = PlaybackReference()
        tone = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)  # 0.1 s @ 16 kHz
        ref.add(tone, SAMPLE_RATE, start_t=10.0)
        out = ref.read(10.05, 1600)  # second half, then silence
        np.testing.assert_allclose(out[:800], tone[800:], atol=1e-6)
        assert not out[800:].any()

    def test_silence_before_playback_is_zeros(self):
        ref = PlaybackReference()
        ref.add(np.ones(160, dtype=np.float32), SAMPLE_RATE, start_t=5.0)
        assert not ref.read(4.0, 160).any()

    def test_24khz_audio_is_resampled_to_16khz(self):
        ref = PlaybackReference()
        ref.add(np.ones(24_000, dtype=np.float32), 24_000, start_t=0.0)  # 1 s
        assert ref.read(0.0, SAMPLE_RATE).all()
        assert not ref.read(1.01, 160).any()

    def test_clear_from_drops_audio_after_the_stop(self):
        ref = PlaybackReference()
        ref.add(np.ones(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE, start_t=0.0)
        ref.add(np.ones(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE, start_t=1.0)
        ref.clear_from(0.5)
        assert ref.read(0.0, 8000).all()
        assert not ref.read(0.5, SAMPLE_RATE).any()

    def test_old_audio_is_pruned(self):
        ref = PlaybackReference()
        ref.add(np.ones(160, dtype=np.float32), SAMPLE_RATE, start_t=0.0)
        ref.add(np.ones(160, dtype=np.float32), SAMPLE_RATE, start_t=1000.0)
        assert not ref.read(0.0, 160).any()

    def test_audio_service_feeds_and_clears_the_reference(self, mock_audio_service):
        ref = PlaybackReference()
        mock_audio_service.playback_reference = ref
        before = time.perf_counter()
        mock_audio_service.write_audio_chunk(np.ones(24_000, dtype=np.float32), 24_000)
        assert ref.read(before + 0.1, 160).all()
        mock_audio_service.clear_buffer()
        assert not ref.read(time.perf_counter() + 0.1, 160).any()


class TestMicClock:
    def test_steady_stream_ignores_arrival_jitter(self):
        clock = _MicClock()
        t0 = clock.place(512, 100.032)
        t1 = clock.place(512, 100.070)  # 6 ms late: still the next 32 ms slot
        assert t1 - t0 == pytest.approx(0.032)
        assert clock.reanchors == 0

    def test_stall_reanchors(self):
        clock = _MicClock()
        clock.place(512, 100.032)
        t = clock.place(512, 103.0)  # 3 s gap
        assert t == pytest.approx(103.0 - 0.032)
        assert clock.reanchors == 1


# ---------------------------------------------------------------------------
# Echo canceller
# ---------------------------------------------------------------------------

class TestFactory:
    def test_disabled_returns_none(self):
        assert create_echo_canceller(False, PlaybackReference()) is None

    def test_missing_package_returns_none(self, monkeypatch):
        import builtins  # noqa: PLC0415

        real_import = builtins.__import__

        def _no_livekit(name, *args, **kwargs):
            if name == "livekit":
                raise ImportError("no livekit")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _no_livekit)
        assert create_echo_canceller(True, PlaybackReference()) is None


def _speech_like(seconds: float, seed: int) -> np.ndarray:
    """Noise shaped by a ~4 Hz syllable envelope (stands in for speech)."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    envelope = np.clip(np.sin(2 * np.pi * 4 * t), 0, None) ** 2
    return (rng.standard_normal(n) * envelope * 0.3).astype(np.float32)


def _db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(x ** 2) + 1e-12))


@pytest.mark.skipif(not _HAS_LIVEKIT, reason="livekit not installed")
class TestWebRtcEchoCanceller:
    def _run(self, mic: np.ndarray, ref: PlaybackReference, t0: float) -> np.ndarray:
        aec = create_echo_canceller(True, ref)
        assert aec is not None
        out = []
        for i in range(0, mic.size - 511, 512):
            arrival = t0 + (i + 512) / SAMPLE_RATE
            out.append(aec.process(mic[i:i + 512], arrival))
        aec.close()
        return np.concatenate(out)

    def test_removes_delayed_echo_of_the_reference(self):
        played = _speech_like(5.0, seed=1)
        ref = PlaybackReference()
        t0 = 1000.0
        ref.add(played, SAMPLE_RATE, start_t=t0)
        # Echo: 120 ms later (output + input latency), quieter, room-smeared.
        delay = int(0.12 * SAMPLE_RATE)
        echo = np.convolve(played, [0.5, 0.2, 0.1])[: played.size]
        mic = np.concatenate([np.zeros(delay, dtype=np.float32), echo])[: played.size]
        out = self._run(mic.astype(np.float32), ref, t0)
        tail = slice(int(2.0 * SAMPLE_RATE), out.size)  # after convergence
        assert _db(mic[tail]) - _db(out[tail]) > 15.0

    def test_keeps_the_user_when_nothing_is_playing(self):
        user = _speech_like(3.0, seed=2)
        out = self._run(user, PlaybackReference(), 1000.0)
        # One 10 ms frame of latency; level within a few dB.
        aligned = out[FRAME_SAMPLES:]
        assert abs(_db(aligned[SAMPLE_RATE:]) - _db(user[SAMPLE_RATE: aligned.size])) < 3.0

    def test_output_length_matches_input(self):
        aec = create_echo_canceller(True, PlaybackReference())
        for n in (512, 512, 160, 1000):
            assert aec.process(np.zeros(n, dtype=np.float32), time.perf_counter()).size == n
        aec.close()


# ---------------------------------------------------------------------------
# Spoken-text overlap
# ---------------------------------------------------------------------------

class TestEchoOverlap:
    def test_own_words_score_high(self):
        log = SpokenLog()
        log.add("I understand. Sometimes it feels like everything is happening at once.")
        assert echo_overlap("sometimes it feels like everything", log.recent_words()) == 1.0

    def test_different_words_score_low(self):
        log = SpokenLog()
        log.add("I understand. Sometimes it feels like everything is happening at once.")
        assert echo_overlap("wait, that's not what I meant", log.recent_words()) < 0.4

    def test_old_speech_expires(self):
        log = SpokenLog(window_s=30.0)
        log.add("hello there friend", t=0.0)
        assert log.recent_words(now=100.0) == []

    def test_empty_inputs(self):
        assert echo_overlap("", ["a"]) == 0.0
        assert echo_overlap("hello", []) == 0.0


# ---------------------------------------------------------------------------
# WebSocket guards
# ---------------------------------------------------------------------------

def _records(path: Path, timeout_s: float = 3.0) -> list[dict]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.exists():
            recs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
            turns = [r for r in recs if r["type"] == "turn"]
            if turns:
                return turns
        time.sleep(0.02)
    return []


class TestWhisperStockPhrase:
    @pytest.mark.parametrize("text", ["Thank you.", "thank you", "Thanks!", "Bye-bye.",
                                      "Thanks for watching!", " you "])
    def test_stock_phrases_match(self, text):
        assert is_whisper_stock_phrase(text)

    @pytest.mark.parametrize("text", ["Thank you, that helps a lot.", "Stop.", "Wait, stop.",
                                      "Yeah.", "", "you know what I mean"])
    def test_real_replies_do_not_match(self, text):
        assert not is_whisper_stock_phrase(text)


class TestWebSocketEchoGuards:
    @pytest.fixture()
    def playing(self, monkeypatch):
        """Controls AudioService.is_playing: playing[0] = True while Maya talks."""
        from src.services.audio_service import AudioService  # noqa: PLC0415

        state = [False]
        monkeypatch.setattr(AudioService, "is_playing", property(lambda self: state[0]))
        return state

    def _send(self, client, mock_vad, events: list, n_chunks: int, on_chunk=None) -> None:
        mock_vad.process_chunk.side_effect = itertools.chain(events, itertools.repeat(None))
        chunk = pcm_bytes(np.full(512, 0.1, dtype=np.float32))
        with client.websocket_connect("/ws") as ws:
            ws.receive_json()
            for i in range(n_chunks):
                if on_chunk is not None:
                    on_chunk(i)
                ws.send_bytes(chunk)
                msg = ws.receive_json()
                while msg["type"] != "viz":
                    msg = ws.receive_json()
            time.sleep(0.3)  # let any started turn run

    def test_short_sound_while_maya_speaks_is_ignored(
        self, test_app, mock_stt_service, caplog, playing
    ):
        client, mock_vad = test_app
        playing[0] = True
        # 4 chunks (~130 ms) of "speech": shorter than the 400 ms barge-in.
        events = [{"start": 0.0}, None, None, None, {"end": 0.2}]
        with caplog.at_level("INFO", logger="src.main"):
            self._send(client, mock_vad, events, n_chunks=8)
        assert "user interrupted Maya" not in caplog.text  # Maya kept talking
        mock_stt_service.transcribe.assert_not_called()

    @pytest.mark.parametrize("heard, stops", [
        ("wait, stop for a second", True),   # the user
        ("", False),                          # echo too garbled for words
        ("it feels like everything", False),  # Maya's own words
        ("Thank you.", False),                # Whisper inventing words from echo
    ])
    def test_sustained_sound_stops_maya_only_for_the_users_words(
        self, test_app, mock_stt_service, monkeypatch, caplog, playing, heard, stops
    ):
        import src.main as main_module  # noqa: PLC0415

        client, mock_vad = test_app
        monkeypatch.setattr(main_module, "spoken_log", SpokenLog())
        main_module.spoken_log.add("Sometimes it feels like everything is happening at once.")
        mock_stt_service.transcribe.side_effect = lambda *_a: heard
        playing[0] = True
        n = main_module.settings.echo.barge_in_min_ms * 16 // 512 + 6
        events = [{"start": 0.0}] + [None] * n
        with caplog.at_level("INFO", logger="src.main"):
            self._send(client, mock_vad, events, n_chunks=n + 1)
        assert ("user interrupted Maya" in caplog.text) is stops
        assert mock_stt_service.transcribe.call_count >= 1

    def test_without_verification_duration_alone_stops_maya(
        self, test_app, mock_stt_service, monkeypatch, caplog, playing
    ):
        import src.main as main_module  # noqa: PLC0415

        client, mock_vad = test_app
        monkeypatch.setattr(main_module.settings.echo, "verify_barge_in", False)
        playing[0] = True
        n = main_module.settings.echo.barge_in_min_ms * 16 // 512 + 2
        with caplog.at_level("INFO", logger="src.main"):
            self._send(client, mock_vad, [{"start": 0.0}] + [None] * n, n_chunks=n + 1)
        assert "user interrupted Maya" in caplog.text
        mock_stt_service.transcribe.assert_not_called()

    def test_short_real_interruption_waits_for_its_check(
        self, test_app, mock_stt_service, mock_llm_service, monkeypatch, caplog, playing
    ):
        """"Stop!" ends before its check returns: held, then stops Maya and is answered."""
        import threading  # noqa: PLC0415

        import src.main as main_module  # noqa: PLC0415

        client, mock_vad = test_app
        release = threading.Event()
        calls: list[int] = []

        def _slow(*_a):
            calls.append(1)
            if len(calls) == 1:  # the barge-in check: finishes after the VAD end
                release.wait(2.0)
            return "stop please"

        mock_stt_service.transcribe.side_effect = _slow
        mock_llm_service.generate_stream.side_effect = lambda *a, **k: iter(["Okay, stopping."])
        playing[0] = True
        n = main_module.settings.echo.barge_in_min_ms * 16 // 512 + 1
        events = [{"start": 0.0}] + [None] * n + [{"end": 0.6}]

        def _on_chunk(i: int) -> None:
            if i == n + 3:
                release.set()  # check returns while the utterance is held

        with caplog.at_level("INFO", logger="src.main"):
            self._send(client, mock_vad, events, n_chunks=n + 12, on_chunk=_on_chunk)
        assert "user interrupted Maya (verified" in caplog.text
        mock_llm_service.generate_stream.assert_called_once()

    def test_hanging_up_stops_maya(self, test_app, monkeypatch):
        import src.main as main_module  # noqa: PLC0415

        client, mock_vad = test_app
        cleared = []
        monkeypatch.setattr(main_module.audio_service, "clear_buffer", lambda: cleared.append(1))
        self._send(client, mock_vad, [], n_chunks=2)
        assert cleared == [1]

    def test_transcript_of_mayas_own_words_is_dropped(
        self, test_app, mock_stt_service, mock_llm_service, monkeypatch, tmp_path, playing
    ):
        import src.main as main_module  # noqa: PLC0415

        client, mock_vad = test_app
        log_path = tmp_path / "turns.jsonl"
        monkeypatch.setattr(main_module, "turn_log", TurnLog(log_path))
        monkeypatch.setattr(main_module, "spoken_log", SpokenLog())
        main_module.spoken_log.add("Sometimes it feels like everything is happening at once.")
        mock_stt_service.transcribe.side_effect = lambda *_a: "it feels like everything"
        n = main_module.settings.echo.barge_in_min_ms * 16 // 512 + 2
        events = [{"start": 0.0}] + [None] * n + [{"end": 1.0}]

        def _stop_playing(i: int) -> None:
            playing[0] = i < n  # Maya was talking when it started; done by the end

        playing[0] = True
        self._send(client, mock_vad, events, n_chunks=n + 4, on_chunk=_stop_playing)
        mock_llm_service.generate_stream.assert_not_called()
        (rec,) = _records(log_path)
        assert rec["values"]["status"] == "echo"
        assert rec["values"]["heard_during_playback"] is True

    def test_stock_phrase_heard_during_playback_is_dropped(
        self, test_app, mock_stt_service, mock_llm_service, monkeypatch, tmp_path, playing
    ):
        """Session cf15979c: an invented "Thank you." over her reply was answered."""
        import src.main as main_module  # noqa: PLC0415

        client, mock_vad = test_app
        log_path = tmp_path / "turns.jsonl"
        monkeypatch.setattr(main_module, "turn_log", TurnLog(log_path))
        monkeypatch.setattr(main_module, "spoken_log", SpokenLog())
        mock_stt_service.transcribe.side_effect = lambda *_a: "Thank you."
        n = main_module.settings.echo.barge_in_min_ms * 16 // 512 + 2
        events = [{"start": 0.0}] + [None] * n + [{"end": 1.0}]
        playing[0] = True
        self._send(client, mock_vad, events, n_chunks=n + 4,
                   on_chunk=lambda i: playing.__setitem__(0, i < n))
        mock_llm_service.generate_stream.assert_not_called()
        (rec,) = _records(log_path)
        assert rec["values"]["status"] == "stock_phrase"

    def test_thank_you_after_maya_finishes_is_answered(
        self, test_app, mock_stt_service, mock_llm_service, playing
    ):
        client, mock_vad = test_app
        mock_stt_service.transcribe.side_effect = lambda *_a: "Thank you."
        mock_llm_service.generate_stream.side_effect = lambda *a, **k: iter(["You're welcome."])
        playing[0] = False
        self._send(client, mock_vad, [{"start": 0.0}, None, None, {"end": 0.5}], n_chunks=8)
        mock_llm_service.generate_stream.assert_called_once()

    def test_real_reply_heard_during_playback_is_kept(
        self, test_app, mock_stt_service, mock_llm_service, monkeypatch, tmp_path, playing
    ):
        import src.main as main_module  # noqa: PLC0415

        client, mock_vad = test_app
        log_path = tmp_path / "turns.jsonl"
        monkeypatch.setattr(main_module, "turn_log", TurnLog(log_path))
        monkeypatch.setattr(main_module, "spoken_log", SpokenLog())
        main_module.spoken_log.add("Sometimes it feels like everything is happening at once.")
        mock_stt_service.transcribe.side_effect = lambda *_a: "wait, that's not what I meant"
        mock_llm_service.generate_stream.side_effect = lambda *a, **k: iter(["Oh, sorry about that."])
        n = main_module.settings.echo.barge_in_min_ms * 16 // 512 + 2
        events = [{"start": 0.0}] + [None] * n + [{"end": 1.0}]
        playing[0] = True
        self._send(client, mock_vad, events, n_chunks=n + 4,
                   on_chunk=lambda i: playing.__setitem__(0, i < n))
        mock_llm_service.generate_stream.assert_called_once()

    def test_session_uses_the_echo_canceller(self, test_app, monkeypatch):
        import src.main as main_module  # noqa: PLC0415

        client, mock_vad = test_app
        aec = PassthroughEchoCanceller()
        monkeypatch.setattr(main_module, "echo_canceller_factory", lambda: aec)
        self._send(client, mock_vad, [], n_chunks=5)
        assert aec.calls == 5


def test_recorder_writes_three_channel_echo_diagnostics(tmp_path):
    import wave  # noqa: PLC0415

    from src.recording import SessionRecorder  # noqa: PLC0415

    rec = SessionRecorder(tmp_path / "s.echo.wav", SAMPLE_RATE, channels=3)
    frame = np.zeros((FRAME_SAMPLES, 3), dtype=np.float32)
    frame[:, 1] = 0.5
    rec.write(frame)
    rec.close()
    with wave.open(str(tmp_path / "s.echo.wav"), "rb") as w:
        assert w.getnchannels() == 3 and w.getnframes() == FRAME_SAMPLES
        pcm = np.frombuffer(w.readframes(FRAME_SAMPLES), dtype="<i2").reshape(-1, 3)
    assert (pcm[:, 1] > 16000).all() and not pcm[:, 0].any()


@pytest.mark.skipif(not _HAS_LIVEKIT, reason="livekit not installed")
def test_echo_canceller_tap_sees_mic_reference_and_output():
    ref = PlaybackReference()
    ref.add(np.full(SAMPLE_RATE, 0.25, dtype=np.float32), SAMPLE_RATE, start_t=0.0)
    aec = create_echo_canceller(True, ref)
    seen = []
    aec.tap = lambda mic, r, out: seen.append((mic.size, float(r.max()), out.size))
    aec.process(np.zeros(512, dtype=np.float32), arrival_t=0.032)
    aec.close()
    assert len(seen) == 3 and seen[0] == (FRAME_SAMPLES, pytest.approx(0.25), FRAME_SAMPLES)
