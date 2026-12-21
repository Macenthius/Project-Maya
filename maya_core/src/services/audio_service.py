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

Paced writes (no dropped audio):
  The Rust ring buffer holds 10 s. Kokoro synthesises much faster than real
  time, so a long reply used to overflow it and push_slice() dropped the
  excess (heard as skipped words). The audio thread now waits for free space
  (engine.free_frames()) and writes long chunks in ~1 s pieces. Writes wait in
  the Python queue instead. clear_buffer() also cancels writes that are queued
  or waiting, so barge-in still stops Maya at once.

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

import math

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

# Paced writes: piece size in input samples. 24 × 1024 = 24,576 samples
# ≈ 1.02 s at 24 kHz. A multiple of the Rust resampler's 1024-sample input
# block (lib.rs ensure_resampler), so splitting adds no zero-padding between
# pieces; only the final piece of a chunk is padded, exactly as before.
# One piece resamples to ~49k samples at 48 kHz, far below the 10 s (480k)
# ring buffer, so a waiting piece always fits once the speaker catches up.
_WRITE_PIECE_SAMPLES = 24 * 1024
# Extra room required beyond the piece's resampled length: one resampler
# output block at a 2× ratio (1024 in → 2048 out), so the write always fits.
_WRITE_MARGIN_FRAMES = 2048
# How often the audio thread re-checks free space while waiting.
_SPACE_POLL_S = 0.01
# If free space does not change for this long the device is not consuming
# (stream died, device gone): stop waiting and write anyway (may drop).
_STALL_TIMEOUT_S = 3.0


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
        self._next_poll = 0.0  # audio thread only

        # Set by clear_buffer() (any thread) so the audio thread drops writes
        # that were queued before the clear, including one waiting for space.
        # Cleared by the audio thread when it processes the "clear" command.
        self._clear_requested = threading.Event()
        # Set by stop() so a write waiting for space gives up promptly.
        self._stop_requested = threading.Event()
        # Rough end time (monotonic) of all audio handed to write_audio_chunk;
        # tells the VAD loop whether Maya is still talking. Guarded by lock.
        self._playback_lock = threading.Lock()
        self._audio_until = 0.0
        # Same schedule on the perf_counter clock, for the echo reference.
        self._ref_until = 0.0
        # Optional echo-cancellation reference (echo_service.PlaybackReference):
        # told what is queued to play and when, and when playback is cleared.
        self.playback_reference: Any = None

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
        self._next_poll = time.monotonic() + self._device_poll_s

        while True:
            # Without polling, block until a command arrives. With polling,
            # wake up at least every device_poll_s to check the default device
            # (also checked between commands, so a busy queue cannot delay it).
            timeout = max(0.0, self._next_poll - time.monotonic()) if polling else None
            try:
                cmd = self._cmd_queue.get(timeout=timeout)
            except queue.Empty:
                cmd = None
            if polling:
                self._maybe_poll_device(engine)
            if cmd is None:
                continue
            if cmd is _STOP_SENTINEL:
                break

            action = cmd[0]
            try:
                if action == "write":
                    _, data, input_rate, on_written = cmd
                    written = self._write_paced(engine, data, input_rate, on_written, polling)
                    logger.debug(
                        "AudioService: wrote %d samples (input %d Hz → device rate).",
                        written,
                        input_rate,
                    )
                elif action == "clear":
                    engine.clear_buffer()
                    self._clear_requested.clear()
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

    def _write_paced(
        self,
        engine: Any,
        data: np.ndarray,
        input_rate: int,
        on_written: Callable[[int], None] | None,
        polling: bool,
    ) -> int:
        """Write one TTS chunk without overflowing the ring buffer (audio thread only).

        Returns the number of device-rate samples written. on_written runs once,
        after the first piece is in the ring buffer (time-to-first-audio mark).
        """
        paced = hasattr(engine, "free_frames")  # old builds / mock: write at once
        pieces = (
            [data[i:i + _WRITE_PIECE_SAMPLES] for i in range(0, data.size, _WRITE_PIECE_SAMPLES)]
            if paced else [data]
        )
        written = 0
        for index, piece in enumerate(pieces):
            if self._clear_requested.is_set():
                break  # queued before an interrupt: stale, drop it
            if paced:
                needed = math.ceil(piece.size * self._device_sample_rate / input_rate)
                if not self._wait_for_space(engine, needed + _WRITE_MARGIN_FRAMES, polling):
                    break
            if _RUST_AUDIO_AVAILABLE:
                n = engine.write_numpy(piece, input_rate)
            else:
                n = engine.write_resampled(piece.tolist(), input_rate)
            written += n if isinstance(n, int) else 0
            if index == 0 and on_written is not None:
                # Timing hook: runs right after the first Rust push returns.
                on_written(written)
        return written

    def _wait_for_space(self, engine: Any, needed: int, polling: bool) -> bool:
        """Block until the ring buffer has `needed` free samples.

        Returns False if the write should be dropped (clear_buffer() or stop()
        was called meanwhile). Keeps following the output device while waiting;
        a device switch empties the buffer, which ends the wait.
        """
        last_free = -1
        changed_at = time.monotonic()
        while True:
            if self._clear_requested.is_set() or self._stop_requested.is_set():
                return False
            free = engine.free_frames()
            if free >= needed:
                return True
            now = time.monotonic()
            if free != last_free:
                last_free, changed_at = free, now
            elif now - changed_at > _STALL_TIMEOUT_S:
                logger.warning(
                    "AudioService: output buffer not draining for %.0f s — writing anyway.",
                    _STALL_TIMEOUT_S,
                )
                return True
            if polling:
                self._maybe_poll_device(engine)
            time.sleep(_SPACE_POLL_S)

    def _maybe_poll_device(self, engine: Any) -> None:
        """Check the default output device if a poll is due (audio thread only)."""
        if time.monotonic() >= self._next_poll:
            self._poll_output_device(engine)
            self._next_poll = time.monotonic() + self._device_poll_s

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
        self._stop_requested.set()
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
        # Signal first: writes already queued (or waiting for space) see it and
        # are dropped instead of playing after the interrupt.
        self._clear_requested.set()
        with self._playback_lock:
            self._audio_until = 0.0
            self._ref_until = 0.0
        if self.playback_reference is not None:
            self.playback_reference.clear_from(time.perf_counter())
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

        duration = data.size / input_rate
        with self._playback_lock:
            now = time.monotonic()
            self._audio_until = max(self._audio_until, now) + duration
            # Plays right after what is already queued, or now if nothing is.
            ref_start = max(self._ref_until, time.perf_counter())
            self._ref_until = ref_start + duration
        if self.playback_reference is not None:
            self.playback_reference.add(data, input_rate, ref_start)

        # Copy the array before enqueuing — the caller's buffer may be reused.
        self._cmd_queue.put(("write", data.copy(), input_rate, on_written))

    @property
    def is_playing(self) -> bool:
        """True while audio handed to write_audio_chunk is probably still playing.

        An estimate (queued duration, from the moment of each write call), good
        enough to decide whether user speech is a barge-in.
        """
        with self._playback_lock:
            return time.monotonic() < self._audio_until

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
