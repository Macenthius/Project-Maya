"""
test_audio_pacing.py — Long replies must not overflow the playback buffer.

A fake engine models the Rust ring buffer: a fixed capacity, writes that drop
whatever does not fit (like push_slice), and a "speaker" thread that drains
it. No Rust build, speaker or GPU needed.
"""

import math
import threading
import time
from unittest.mock import patch

import numpy as np

import src.services.audio_service as audio_module
from src.services.audio_service import AudioService, MockAudioEngine

DEVICE_RATE = 48_000
TTS_RATE = 24_000
# 2 s of device audio: small, so tests overflow it quickly, but larger than one
# write piece (~1.02 s), as the real 10 s Rust buffer is.
CAPACITY = 96_000
DRAIN_PER_TICK = 9_600  # drained every 5 ms → ~40× real time, keeps tests fast


class _RingEngine(MockAudioEngine):
    """Ring buffer with capacity, drops on overflow, drained by a thread."""

    instances: list["_RingEngine"] = []

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.buffered = 0
        self.accepted = 0
        self.dropped = 0
        self.piece_sizes: list[int] = []
        self.draining = True
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._drain, daemon=True)
        _RingEngine.instances.append(self)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _drain(self) -> None:
        while not self._stop.is_set():
            with self.lock:
                if self.draining:
                    self.buffered = max(0, self.buffered - DRAIN_PER_TICK)
            time.sleep(0.005)

    def device_sample_rate(self) -> int:
        return DEVICE_RATE

    def free_frames(self) -> int:
        with self.lock:
            return CAPACITY - self.buffered

    def write_resampled(self, data: list[float], input_rate: int) -> int:
        out = math.ceil(len(data) * DEVICE_RATE / input_rate)
        with self.lock:
            self.piece_sizes.append(len(data))
            fits = min(out, CAPACITY - self.buffered)
            self.buffered += fits
            self.accepted += fits
            self.dropped += out - fits
        return fits

    def write_numpy(self, data: np.ndarray, input_rate: int) -> int:
        # The audio thread uses this path when the real Rust module is
        # importable (the patch on _RUST_AUDIO_AVAILABLE ends after start()).
        return self.write_resampled(data.tolist(), input_rate)

    def clear_buffer(self) -> None:
        with self.lock:
            self.buffered = 0


def _start() -> tuple[AudioService, _RingEngine]:
    _RingEngine.instances.clear()
    with patch.object(audio_module, "_RUST_AUDIO_AVAILABLE", False), \
         patch.object(audio_module, "MockAudioEngine", _RingEngine):
        svc = AudioService(device_poll_s=0)
        svc.start()
    return svc, _RingEngine.instances[0]


def _drain_queue(svc: AudioService, timeout_s: float = 5.0) -> None:
    done = threading.Event()
    svc.run_on_audio_thread(lambda _e: done.set())
    assert done.wait(timeout_s), "audio thread did not finish queued writes"


class TestPacedWrites:
    def test_long_reply_is_not_dropped(self):
        svc, engine = _start()
        try:
            # 3 sentences × 2 s each = 6 s of audio into a 2 s buffer.
            for _ in range(3):
                svc.write_audio_chunk(np.zeros(2 * TTS_RATE, dtype=np.float32), TTS_RATE)
            _drain_queue(svc)
            assert engine.dropped == 0
            assert engine.accepted == 3 * 2 * DEVICE_RATE
        finally:
            svc.stop()

    def test_pieces_are_resampler_block_multiples(self):
        svc, engine = _start()
        try:
            n = 3 * audio_module._WRITE_PIECE_SAMPLES + 1000
            svc.write_audio_chunk(np.zeros(n, dtype=np.float32), TTS_RATE)
            _drain_queue(svc)
            assert engine.piece_sizes[:-1] == [audio_module._WRITE_PIECE_SAMPLES] * 3
            assert engine.piece_sizes[-1] == 1000
            assert all(size % 1024 == 0 for size in engine.piece_sizes[:-1])
        finally:
            svc.stop()

    def test_on_written_fires_once_after_first_piece(self):
        svc, _ = _start()
        try:
            seen: list[int] = []
            n = 2 * audio_module._WRITE_PIECE_SAMPLES
            svc.write_audio_chunk(np.zeros(n, dtype=np.float32), TTS_RATE, on_written=seen.append)
            _drain_queue(svc)
            piece_out = audio_module._WRITE_PIECE_SAMPLES * DEVICE_RATE // TTS_RATE
            assert seen == [piece_out]
        finally:
            svc.stop()

    def test_clear_drops_waiting_and_queued_writes(self):
        svc, engine = _start()
        try:
            with engine.lock:
                engine.draining = False  # speaker "stuck": writes must wait
            for _ in range(4):
                svc.write_audio_chunk(np.zeros(TTS_RATE // 2, dtype=np.float32), TTS_RATE)
            time.sleep(0.1)  # first chunks fill the buffer; the next one waits
            svc.clear_buffer()  # barge-in
            _drain_queue(svc, timeout_s=2.0)
            # Not everything was written, and nothing was dropped by overflow.
            assert engine.accepted < 4 * (DEVICE_RATE // 2)
            assert engine.dropped == 0
            # After the clear, new writes play normally again.
            with engine.lock:
                engine.draining = True
            before = engine.accepted
            svc.write_audio_chunk(np.zeros(2400, dtype=np.float32), TTS_RATE)
            _drain_queue(svc)
            assert engine.accepted == before + 4800
        finally:
            svc.stop()

    def test_stalled_device_does_not_block_forever(self, monkeypatch):
        monkeypatch.setattr(audio_module, "_STALL_TIMEOUT_S", 0.1)
        svc, engine = _start()
        try:
            with engine.lock:
                engine.draining = False
            for _ in range(3):
                svc.write_audio_chunk(np.zeros(TTS_RATE, dtype=np.float32), TTS_RATE)
            _drain_queue(svc, timeout_s=3.0)  # finishes despite no draining
        finally:
            svc.stop()

    def test_stop_unblocks_a_waiting_write(self):
        svc, engine = _start()
        with engine.lock:
            engine.draining = False
        for _ in range(3):
            svc.write_audio_chunk(np.zeros(TTS_RATE, dtype=np.float32), TTS_RATE)
        time.sleep(0.05)
        t0 = time.monotonic()
        svc.stop()
        assert time.monotonic() - t0 < 1.0


class TestIsPlaying:
    def test_tracks_queued_duration_and_clear(self):
        svc, _ = _start()
        try:
            assert svc.is_playing is False
            svc.write_audio_chunk(np.zeros(TTS_RATE, dtype=np.float32), TTS_RATE)  # 1 s
            assert svc.is_playing is True
            svc.clear_buffer()
            assert svc.is_playing is False
        finally:
            svc.stop()
