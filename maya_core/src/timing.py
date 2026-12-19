"""
timing.py — Per-turn latency marks, written as one JSON line per turn.

Output: logs/turns.jsonl (see config.TimingConfig). Line types:
  {"type": "header", ...}  once per server start: devices, model files, GPU
  {"type": "turn",   ...}  once per utterance: marks, values, VRAM readings

PRIVACY RULE: records hold only IDs, timestamps, durations, lengths and counts.
Never pass transcript text or audio content into set() / mark().

Mark names (milliseconds since "speech_end" in the written record):
  speech_end        VAD reported end of speech (main.py websocket loop)
  lock_acquired     inference_lock taken — pipeline starts
  stt_load_start/end    only on turns where STT had to be (re)loaded
  stt_start/end         faster-whisper transcribe()
  stt_unload_start/end  only on turns where STT was unloaded
  llm_load_start/end    only on the turn that loads the LLM (cold)
  llm_stream_start  generate_stream() called
  llm_first_token   first non-empty streamed token
  llm_last_token    last non-empty streamed token
  first_sentence    first sentence received from the LLM stream
  tts_first_start/end   Kokoro synthesis of the first sentence
  first_enqueued    first audio chunk handed to AudioService (queue put)
  first_written     Rust engine finished resample + ring-buffer push
  audible           first non-muted sample left the device (Rust cpal callback
                    estimate; needs the rebuilt maya_audio, else absent)
  stream_end        LLM → TTS loop finished

Design notes:
  - perf_counter() is monotonic and high-resolution; wall time is recorded
    once per turn only to line records up with other logs.
  - Logging must never break a conversation: every write is wrapped and a
    failure only produces a warning.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

logger = logging.getLogger(__name__)

# Record format version — bump if mark/value names change meaning.
RECORD_VERSION = 1

_BYTES_PER_MB = 1024 * 1024


class VramReader:
    """Reads GPU memory in use via NVML (pynvml). Optional.

    torch.cuda.memory_allocated() is deliberately NOT used: it only counts
    PyTorch tensors and cannot see llama.cpp or CTranslate2 allocations.
    NVML reports what the driver has handed out to the whole process set,
    which is what the VRAM budget is about.
    """

    def __init__(self, gpu_index: int = 0, enabled: bool = True) -> None:
        """Initialise NVML if available.

        Args:
            gpu_index: NVML device index to read.
            enabled: False builds a reader that always returns None
                (used as the import-time default so tests never touch NVML).
        """
        self._nvml: Any = None
        self._handle: Any = None
        if not enabled:
            return
        try:
            import pynvml  # noqa: PLC0415 — optional dependency (nvidia-ml-py)

            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            self._nvml = pynvml
        except Exception as exc:  # ImportError, or no NVIDIA driver present
            logger.info("VRAM readings disabled — pynvml unavailable (%s).", exc)

    @property
    def available(self) -> bool:
        """True if NVML was initialised successfully."""
        return self._handle is not None

    def used_mb(self) -> float | None:
        """Return device memory in use, in MiB, or None if unavailable."""
        if self._handle is None:
            return None
        try:
            info = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
            return round(info.used / _BYTES_PER_MB, 1)
        except Exception:
            logger.debug("NVML memory read failed", exc_info=True)
            return None

    def gpu_info(self) -> dict[str, Any]:
        """Return GPU name, driver version and total memory (None if unavailable)."""
        info: dict[str, Any] = {"gpu_name": None, "gpu_driver": None, "gpu_total_mb": None}
        if self._handle is None:
            return info
        try:
            info["gpu_name"] = _to_str(self._nvml.nvmlDeviceGetName(self._handle))
            info["gpu_driver"] = _to_str(self._nvml.nvmlSystemGetDriverVersion())
            total = self._nvml.nvmlDeviceGetMemoryInfo(self._handle).total
            info["gpu_total_mb"] = round(total / _BYTES_PER_MB, 1)
        except Exception:
            logger.debug("NVML GPU info read failed", exc_info=True)
        return info


def _to_str(value: Any) -> str:
    """NVML returns bytes in older pynvml releases and str in newer ones."""
    return value.decode() if isinstance(value, bytes) else str(value)


class TurnTimer:
    """Collects marks, values and VRAM readings for one conversational turn.

    Thread-safe: marks arrive from the event loop, the executor thread
    (LLM/TTS loop) and the audio thread (Rust write callback).
    """

    def __init__(self, session_id: str, turn_index: int, vram: VramReader | None = None) -> None:
        """Start a turn record.

        Args:
            session_id: Short random ID of the WebSocket session (not user data).
            turn_index: 1-based turn number within the session.
            vram: Optional VRAM reader for phase-boundary readings.
        """
        self.session_id = session_id
        self.turn_index = turn_index
        self.turn_id = f"{session_id}-{turn_index}"
        self._wall_start = time.time()
        self._marks: dict[str, float] = {}
        self._values: dict[str, Any] = {}
        self._vram_mb: dict[str, float | None] = {}
        self._vram_reader = vram
        self._lock = threading.Lock()

    def mark(self, name: str, once: bool = False) -> None:
        """Record perf_counter() now under `name`.

        Args:
            name: Mark name (see module docstring).
            once: If True, keep the first value and ignore later calls.
        """
        self.mark_at(name, perf_counter(), once=once)

    def mark_at(self, name: str, t: float, once: bool = False) -> None:
        """Record an already-taken perf_counter() value under `name`."""
        with self._lock:
            if once and name in self._marks:
                return
            self._marks[name] = t

    def has(self, name: str) -> bool:
        """True if `name` has been marked."""
        with self._lock:
            return name in self._marks

    def get(self, name: str) -> float | None:
        """Return the raw perf_counter() value of a mark, or None."""
        with self._lock:
            return self._marks.get(name)

    def set(self, key: str, value: Any) -> None:
        """Store a number, bool or short status string. Never user content."""
        with self._lock:
            self._values[key] = value

    def value(self, key: str) -> Any:
        """Return a stored value, or None."""
        with self._lock:
            return self._values.get(key)

    def vram(self, phase: str) -> None:
        """Store a VRAM reading (MiB, or None without NVML) for a phase boundary."""
        reading = self._vram_reader.used_mb() if self._vram_reader else None
        with self._lock:
            self._vram_mb[phase] = reading

    def to_record(self) -> dict[str, Any]:
        """Build the JSON-serialisable turn record.

        Marks are converted to milliseconds since "speech_end" (or the
        earliest mark, if speech_end is missing).
        """
        with self._lock:
            marks = dict(self._marks)
            values = dict(self._values)
            vram_mb = dict(self._vram_mb)
        base = marks.get("speech_end", min(marks.values(), default=0.0))
        return {
            "type": "turn",
            "v": RECORD_VERSION,
            "turn_id": self.turn_id,
            "session_id": self.session_id,
            "turn_index": self.turn_index,
            "wall_time": _iso(self._wall_start),
            "marks_ms": {k: round((t - base) * 1000.0, 2) for k, t in marks.items()},
            "values": values,
            "vram_mb": vram_mb,
        }


class AudibleProbe:
    """Reads the Rust engine's "first audible sample" timestamp, if it has one.

    The Rust callback records when the first non-muted sample after an empty
    buffer was played (ns on its own monotonic clock). arm() resets it before a
    reply's first chunk; read() converts it to the perf_counter() timeline.

    Every method runs on the audio thread (the engine is unsendable). Old Rust
    builds and MockAudioEngine lack the methods: read() then returns None.

    An arm sequence number guards against a race: if the next turn re-arms the
    engine before this turn's record is read, read() returns None rather than
    the next turn's onset.
    """

    def __init__(self) -> None:
        self._seq = 0
        self._lock = threading.Lock()

    @staticmethod
    def supported(engine: Any) -> bool:
        """True if the engine exposes the audible-timestamp API."""
        return engine is not None and all(
            hasattr(engine, name) for name in ("arm_audible", "audible_ns", "audio_clock_ns")
        )

    def arm(self, engine: Any) -> int | None:
        """Reset the engine's onset timestamp. Returns the arm sequence number."""
        if not self.supported(engine):
            return None
        try:
            engine.arm_audible()
        except Exception:
            logger.warning("AudibleProbe: arm_audible failed", exc_info=True)
            return None
        with self._lock:
            self._seq += 1
            return self._seq

    def read(self, engine: Any, seq: int | None) -> float | None:
        """Return the onset as a perf_counter() value, or None if unknown."""
        if seq is None or not self.supported(engine):
            return None
        with self._lock:
            if seq != self._seq:
                return None  # re-armed by a later turn
        try:
            onset_ns = engine.audible_ns()
            if onset_ns is None:
                return None
            # Pair the two clocks: both are monotonic, read back to back.
            now_ns = engine.audio_clock_ns()
            now_pc = perf_counter()
        except Exception:
            logger.warning("AudibleProbe: reading audible_ns failed", exc_info=True)
            return None
        return now_pc - (now_ns - onset_ns) / 1e9


class TurnLog:
    """Appends JSON lines to the timing log. Never raises."""

    def __init__(self, path: Path | None, enabled: bool = True) -> None:
        """Configure the log.

        Args:
            path: File to append to. Parent folders are created on first write.
            enabled: False makes every write a no-op.
        """
        self.path = path
        self.enabled = enabled and path is not None
        self._lock = threading.Lock()

    def write(self, record: dict[str, Any]) -> None:
        """Append one record as a single JSON line. Failures are logged, not raised."""
        if not self.enabled:
            return
        try:
            line = json.dumps(record, separators=(",", ":"), default=str)
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
        except Exception:
            logger.warning("Timing log write failed — continuing without it.", exc_info=True)

    def write_header(self, info: dict[str, Any]) -> None:
        """Append the once-per-server-start header line."""
        self.write({"type": "header", "v": RECORD_VERSION, "wall_time": _iso(time.time()), **info})


def _iso(epoch_s: float) -> str:
    """UTC ISO-8601 timestamp with milliseconds."""
    return datetime.fromtimestamp(epoch_s, tz=timezone.utc).isoformat(timespec="milliseconds")
