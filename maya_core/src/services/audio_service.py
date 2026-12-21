"""
audio_service.py — Output-only audio service for Maya Core.

Updated for Phase 5: Uses write_resampled() / write_numpy() instead of
the old .tolist() + write() pattern, eliminating the Python-list copy overhead.

Architecture:
  Audio INPUT: comes from the browser mic over WebSocket binary frames (main.py).
  Audio OUTPUT: Rust engine resamples Kokoro 24kHz → device rate → speakers.

Protocol (what Python calls on the Rust engine):
  engine.start()                              — open speaker stream
  engine.write_resampled(data_list, 24000)   — resample + play (list path)
  engine.write_numpy(np_array, 24000)        — resample + play (zero-copy)
  engine.device_sample_rate()               — query device Hz
  engine.refresh_output_device()            — follow the default device (optional)
  engine.stop()                              — close stream

Device following:
  Windows has no device-change callback in cpal, so the audio thread asks the
  engine every device_poll_s seconds whether the default output device changed
  (headphones plugged in, Bluetooth connected, device unplugged). The engine
  reopens its stream on the new default. Older builds and the mock lack the
  method, and then the stream stays on the device it started on.

Thread-safety note:
  The Rust AudioEngine is marked #[pyclass(unsendable)] — PyO3 panics if any
  method is called from a thread other than the one that created the object.
  AudioService therefore owns a dedicated audio thread that creates and drives
  the engine exclusively. All public methods enqueue commands via a queue.Queue;
  the audio thread is the only consumer. This pattern keeps the engine on one
  thread while allowing callers (including ThreadPoolExecutor workers) to send
  audio from any thread safely.
"""

import logging
import queue
import threading
import time
from typing import Any, Callable, Protocol

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Attempt to import the compiled Rust extension.
# Falls back to MockAudioEngine if not built yet.
# ---------------------------------------------------------------------------
try:
    import maya_audio  # type: ignore
    _RUST_AUDIO_AVAILABLE = True
except ImportError:
    logger.warning(
        "maya_audio Rust extension not found. "
        "Speaker playback will be silenced. Run `maturin develop` in maya_audio/ to build."
    )
    _RUST_AUDIO_AVAILABLE = False
    maya_audio = None  # type: ignore


# ---------------------------------------------------------------------------
# Protocol: defines the contract both real and mock engines satisfy.
# ---------------------------------------------------------------------------
class AudioEngine(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def write_resampled(self, data: list[float], input_rate: int) -> int: ...
    def write_numpy(self, data: np.ndarray, input_rate: int) -> int: ...
    def clear_buffer(self) -> None: ...
    def device_sample_rate(self) -> int: ...


# ---------------------------------------------------------------------------
# AudioService — unified wrapper around whichever engine is available.
# ---------------------------------------------------------------------------
# Kokoro TTS native output rate — Rust resamples this to device rate
_KOKORO_SAMPLE_RATE: int = 24_000

# Sentinel to signal the audio thread to stop
_STOP_SENTINEL = object()


class AudioService:
    """Output-only audio service. Wraps the Rust AudioEngine or its mock.

    The Rust AudioEngine is #[pyclass(unsendable)]: PyO3 panics if any method
    is invoked from a thread other than its creator. To satisfy this constraint
    while allowing callers on any thread (e.g. ThreadPoolExecutor workers), all
    engine operations are dispatched through a queue to a dedicated audio thread
    that owns the engine for its entire lifetime.

    All write methods accept numpy arrays and delegate to the underlying
    Rust engine, which handles resampling (24kHz → device rate).
    """

    def __init__(self, device_poll_s: float = 1.0) -> None:
        """Create the service and its audio thread.

        Args:
            device_poll_s: Seconds between default-output-device checks
                (0 disables following the default device).
        """
        self._running = False
        self._cmd_queue: queue.Queue = queue.Queue()
        self._device_sample_rate: int = 48_000  # Updated after start()
        self._device_poll_s = device_poll_s
        # Written only by the audio thread; read elsewhere for logs/records.
        self._device_name: str = ""
        self.device_switches: int = 0
        # Avoids logging the same reopen failure every poll.
        self._device_error_logged = False

        # The audio thread is created here but the engine is instantiated inside
        # the thread itself so the thread ID is the engine's owner thread.
        self._audio_thread = threading.Thread(
            target=self._audio_loop,
            name="maya-audio",
            daemon=True,
        )
        # Event set by the audio thread once start() has completed and the
        # device sample rate is known.
        self._started_event = threading.Event()
        self._start_error: Exception | None = None

        if _RUST_AUDIO_AVAILABLE:
            logger.info("AudioService: using Rust (cpal + rubato) engine.")
        else:
            logger.info("AudioService: using MockAudioEngine (no speaker output).")

        self._audio_thread.start()

    # ------------------------------------------------------------------
    # Audio thread — owns the engine for its entire lifetime.
    # ------------------------------------------------------------------

    def _audio_loop(self) -> None:
        """Main loop of the dedicated audio thread.

        Creates the engine, calls start(), then processes commands from
        _cmd_queue until the stop sentinel is received.
        """
        if _RUST_AUDIO_AVAILABLE:
            engine = maya_audio.AudioEngine()
        else:
            engine = MockAudioEngine()

        try:
            engine.start()
            self._device_sample_rate = engine.device_sample_rate()
        except Exception as exc:
            self._start_error = exc
            self._started_event.set()
            logger.error("AudioService: engine.start() failed: %s", exc)
            return

        self._device_name = self._engine_device_name(engine)
        self._started_event.set()  # Unblock AudioService.start()

        polling = self._device_poll_s > 0 and hasattr(engine, "refresh_output_device")
        next_poll = time.monotonic() + self._device_poll_s

        while True:
            # Without polling, block until a command arrives. With polling,
            # wake up at least every device_poll_s to check the default device
            # (also checked between commands, so a busy queue cannot delay it).
            timeout = max(0.0, next_poll - time.monotonic()) if polling else None
            try:
                cmd = self._cmd_queue.get(timeout=timeout)
            except queue.Empty:
                cmd = None
            if polling and time.monotonic() >= next_poll:
                self._poll_output_device(engine)
                next_poll = time.monotonic() + self._device_poll_s
            if cmd is None:
                continue
            if cmd is _STOP_SENTINEL:
                break

            action = cmd[0]
            try:
                if action == "write":
                    _, data, input_rate, on_written = cmd
                    if _RUST_AUDIO_AVAILABLE:
                        written = engine.write_numpy(data, input_rate)
                    else:
                        written = engine.write_resampled(data.tolist(), input_rate)
                    logger.debug(
                        "AudioService: wrote %d samples (input %d Hz → device rate).",
                        written if isinstance(written, int) else 0,
                        input_rate,
                    )
                    if on_written is not None:
                        # Timing hook: runs right after the Rust push returns.
                        on_written(written if isinstance(written, int) else 0)
                elif action == "clear":
                    engine.clear_buffer()
                elif action == "call":
                    # Runs after every command queued before it (FIFO), with
                    # access to the engine, which must stay on this thread.
                    cmd[1](engine)
            except Exception as exc:
                logger.error("AudioService audio thread error (action=%s): %s", action, exc, exc_info=True)

        try:
            engine.stop()
        except Exception as exc:
            logger.error("AudioService: engine.stop() failed: %s", exc)

    def _poll_output_device(self, engine: Any) -> None:
        """Ask the engine to follow the default output device (audio thread only)."""
        try:
            switched = engine.refresh_output_device()
        except Exception as exc:
            if not self._device_error_logged:
                logger.error("AudioService: could not open the new output device: %s", exc)
                self._device_error_logged = True
            return
        self._device_error_logged = False
        if not switched:
            return
        self.device_switches += 1
        self._device_sample_rate = engine.device_sample_rate()
        old, self._device_name = self._device_name, self._engine_device_name(engine)
        logger.info(
            "AudioService: output device switched '%s' -> '%s' (%d Hz).",
            old,
            self._device_name,
            self._device_sample_rate,
        )

    @staticmethod
    def _engine_device_name(engine: Any) -> str:
        """Engine's current output device name, or "" if it cannot tell."""
        try:
            return str(engine.output_device_name()) if hasattr(engine, "output_device_name") else ""
        except Exception:
            logger.warning("AudioService: output_device_name() failed", exc_info=True)
            return ""

    # ------------------------------------------------------------------
    # Public API — safe to call from any thread.
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Wait for the audio thread to open the speaker stream.

        Blocks until the engine has started and the device sample rate is known.
        Raises if the engine failed to start.
        """
        self._started_event.wait()
        if self._start_error is not None:
            raise self._start_error
        self._running = True
        logger.info("AudioService started. Device sample rate: %d Hz.", self._device_sample_rate)

    def stop(self) -> None:
        """Signal the audio thread to close the stream and exit."""
        self._running = False
        self._cmd_queue.put(_STOP_SENTINEL)
        self._audio_thread.join(timeout=5.0)
        logger.info("AudioService stopped.")

    def clear_buffer(self) -> None:
        """Mute and drain the audio ring buffer immediately.

        Sets the mute flag in the Rust engine. The cpal callback will drain
        all buffered samples silently (outputting zeros) until the ring buffer
        is empty, then clear the flag automatically.

        Call this when the user interrupts Maya to stop stale TTS audio from
        continuing to play after the pipeline has halted new generation.
        """
        if not self._running:
            return
        self._cmd_queue.put(("clear",))

    def write_audio_chunk(
        self,
        data: np.ndarray,
        input_rate: int = _KOKORO_SAMPLE_RATE,
        on_written: Callable[[int], None] | None = None,
    ) -> None:
        """Write a float32 numpy array to the speaker. Rust resamples internally.

        This is the primary audio output path. Called once per TTS sentence chunk.
        Safe to call from any thread — dispatches to the dedicated audio thread.

        Args:
            data: float32 PCM in [-1.0, 1.0] at input_rate Hz.
            input_rate: Source sample rate. Default 24,000 Hz (Kokoro native).
            on_written: Optional callback run on the audio thread after the
                engine write returns, with the number of samples written.
                Used for latency marks; must be fast and must not raise.
        """
        if not self._running:
            return
        if data.size == 0:
            return

        if data.dtype != np.float32:
            data = data.astype(np.float32)

        # Copy the array before enqueuing — the caller's buffer may be reused.
        self._cmd_queue.put(("write", data.copy(), input_rate, on_written))

    def run_on_audio_thread(self, fn: Callable[[Any], None]) -> None:
        """Run fn(engine) on the audio thread, after all commands queued so far.

        Used to finalise per-turn timing records once the turn's audio writes
        have been processed. If the service is not running, fn(None) runs
        immediately on the caller's thread.

        Args:
            fn: Callable taking the engine (or None). Exceptions are logged.
        """
        if not self._running:
            try:
                fn(None)
            except Exception:
                logger.exception("AudioService: run_on_audio_thread callback failed")
            return
        self._cmd_queue.put(("call", fn))

    @property
    def device_sample_rate(self) -> int:
        """Return the hardware device's native sample rate."""
        return self._device_sample_rate

    @property
    def device_name(self) -> str:
        """Name of the output device in use ("" for the mock or old builds)."""
        return self._device_name


# ---------------------------------------------------------------------------
# MockAudioEngine — silent no-op for environments without the Rust build.
# ---------------------------------------------------------------------------
class MockAudioEngine:
    """Silent no-op engine. Used when maya_audio extension is not compiled."""

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def write_resampled(self, data: list[float], input_rate: int) -> int:
        return len(data)

    def write_numpy(self, data: np.ndarray, input_rate: int) -> int:
        return data.size

    def clear_buffer(self) -> None:
        pass  # No buffer to clear in the mock

    def device_sample_rate(self) -> int:
        # Return a sensible default for tests
        return 48_000
