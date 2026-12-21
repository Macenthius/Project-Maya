"""
test_audio_device.py — AudioService follows the default output device.

No Rust build, speaker or headphones needed: a fake engine stands in for the
Rust AudioEngine and reports device changes the way refresh_output_device() does.
"""

import threading
import time
from unittest.mock import patch

import numpy as np

from src.services.audio_service import AudioService, MockAudioEngine

POLL_S = 0.02  # fast polling so tests finish quickly


class _FakeEngine(MockAudioEngine):
    """MockAudioEngine plus the device-following API of the Rust engine."""

    instances: list["_FakeEngine"] = []

    def __init__(self) -> None:
        self.name = "Speakers"
        self.rate = 48_000
        self.pending: str | None = None  # device the "OS" switched to
        self.fail_next = 0  # number of refresh calls that should raise
        self.refresh_calls = 0
        self.lock = threading.Lock()
        _FakeEngine.instances.append(self)

    def device_sample_rate(self) -> int:
        return self.rate

    def output_device_name(self) -> str:
        return self.name

    def refresh_output_device(self) -> bool:
        with self.lock:
            self.refresh_calls += 1
            if self.fail_next:
                self.fail_next -= 1
                raise RuntimeError("device busy")
            if self.pending is None:
                return False
            self.name, self.pending = self.pending, None
            self.rate = 44_100
            return True


def _start(poll_s: float = POLL_S) -> tuple[AudioService, _FakeEngine]:
    _FakeEngine.instances.clear()
    with patch("src.services.audio_service._RUST_AUDIO_AVAILABLE", False), \
         patch("src.services.audio_service.MockAudioEngine", _FakeEngine):
        svc = AudioService(device_poll_s=poll_s)
        svc.start()
    return svc, _FakeEngine.instances[0]


def _wait(cond, timeout_s: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.005)
    return False


class TestOutputDeviceFollowing:
    def test_reports_start_device(self):
        svc, _ = _start()
        try:
            assert svc.device_name == "Speakers"
            assert svc.device_switches == 0
        finally:
            svc.stop()

    def test_switch_updates_name_rate_and_count(self):
        svc, engine = _start()
        try:
            with engine.lock:
                engine.pending = "Headphones"
            assert _wait(lambda: svc.device_name == "Headphones")
            assert svc.device_sample_rate == 44_100
            assert svc.device_switches == 1
        finally:
            svc.stop()

    def test_polls_while_queue_is_busy(self):
        # A steady stream of writes must not starve the device check.
        svc, engine = _start()
        try:
            chunk = np.zeros(240, dtype=np.float32)
            deadline = time.monotonic() + 0.3
            while time.monotonic() < deadline:
                svc.write_audio_chunk(chunk)
                time.sleep(0.001)
            assert engine.refresh_calls >= 3
        finally:
            svc.stop()

    def test_reopen_failure_is_retried_not_fatal(self):
        svc, engine = _start()
        try:
            with engine.lock:
                engine.fail_next = 3
                engine.pending = "Headphones"
            assert _wait(lambda: svc.device_name == "Headphones")
            # The audio thread survived the failures and still runs commands.
            done = threading.Event()
            svc.run_on_audio_thread(lambda _e: done.set())
            assert done.wait(1.0)
        finally:
            svc.stop()

    def test_poll_disabled_never_calls_refresh(self):
        svc, engine = _start(poll_s=0)
        try:
            time.sleep(0.1)
            assert engine.refresh_calls == 0
        finally:
            svc.stop()

    def test_engine_without_device_api_is_fine(self):
        # Old Rust builds and the plain mock: no polling, empty device name.
        with patch("src.services.audio_service._RUST_AUDIO_AVAILABLE", False):
            svc = AudioService(device_poll_s=POLL_S)
            svc.start()
        try:
            assert svc.device_name == ""
            time.sleep(0.05)
            assert svc.device_switches == 0
        finally:
            svc.stop()
