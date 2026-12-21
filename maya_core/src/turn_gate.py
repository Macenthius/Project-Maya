"""
turn_gate.py — Hold a VAD "end of speech" until the user is really done.

Flow for one utterance (one WebSocket session owns one gate):

  VAD end   → begin(): keep the audio, ask the turn detector in a worker
              thread (~0.2 s). The WS loop keeps receiving audio meanwhile.
  each chunk while held → add_silence() then poll():
              detector says complete (p >= threshold)  → commit, reply now
              detector says pausing                    → keep waiting
              silence since last speech >= max pause   → commit anyway
              detector failed                          → commit (fail open)
  VAD start while held → resume(): the user kept talking; the held audio,
              the pause and the new speech continue as ONE utterance.

Waiting time is the larger of audio time (chunks received) and wall-clock
time since the VAD end. Audio time alone stalled live: in session cfaa0397
(2026-12-21) mic chunks arrived ~2 per second while a turn was held, and a
2 s hold took 12-26 s. The WS handler also polls on a timer, so a decision
never waits for the next chunk.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import Executor, Future
from dataclasses import dataclass, field

import numpy as np

from src.services.turn_service import TurnDetector

logger = logging.getLogger(__name__)


@dataclass
class TurnCommit:
    """A finished utterance, ready to become a turn."""

    chunks: list[np.ndarray]  # speech audio (without the silence after the end)
    end_t: float  # perf_counter() at the VAD end that was committed
    decision: str  # "complete" | "timeout" | "error"
    probability: float | None  # detector output; None on error/timeout-before-result
    detect_ms: float | None  # detector run time
    wait_ms: float  # audio time held after the VAD end
    resumes: int  # times the user carried on after a VAD end in this utterance


@dataclass
class _Hold:
    chunks: list[np.ndarray]
    end_t: float
    future: Future
    submitted_t: float
    trailing: list[np.ndarray] = field(default_factory=list)


class EndOfTurnGate:
    """Decides when a VAD end of speech is the end of the user's turn."""

    def __init__(
        self,
        detector: TurnDetector,
        executor: Executor,
        threshold: float,
        hold_limit_s: float,
        chunk_s: float,
    ) -> None:
        """
        Args:
            detector: End-of-turn model (real or mock).
            executor: Where detector calls run (keep it off the event loop).
            threshold: Probability at or above which the turn is complete.
            hold_limit_s: Longest wait after a VAD end before committing anyway.
            chunk_s: Duration of one input chunk (512 samples @ 16 kHz = 0.032 s).
        """
        self._detector = detector
        self._executor = executor
        self._threshold = threshold
        self._hold_limit_s = max(0.0, hold_limit_s)
        self._chunk_s = chunk_s
        self._hold: _Hold | None = None
        self._resumes = 0
        self._detect_ms: float | None = None

    @property
    def held(self) -> bool:
        """True while a candidate end of turn is waiting for a decision."""
        return self._hold is not None

    def begin(self, chunks: list[np.ndarray], end_t: float | None = None) -> None:
        """Hold `chunks` (a VAD-ended utterance) and start the detector on it."""
        if self._hold is not None:
            raise RuntimeError("begin() while a hold is active; call resume() or poll() first")
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        submitted = time.perf_counter()
        future = self._executor.submit(self._timed_predict, audio)
        self._hold = _Hold(chunks=list(chunks), end_t=end_t or submitted,
                           future=future, submitted_t=submitted)

    def _timed_predict(self, audio: np.ndarray) -> tuple[float, float]:
        t0 = time.perf_counter()
        p = self._detector.predict(audio)
        return p, (time.perf_counter() - t0) * 1000

    def add_silence(self, chunk: np.ndarray) -> None:
        """Keep audio received after the VAD end (needed if the user resumes)."""
        if self._hold is not None:
            self._hold.trailing.append(chunk)

    def resume(self) -> list[np.ndarray]:
        """The user carried on: return held audio + the pause, to continue the utterance."""
        if self._hold is None:
            return []
        hold, self._hold = self._hold, None
        hold.future.cancel()  # no-op if already running; its result is ignored
        self._resumes += 1
        logger.info("Turn: user resumed after %.2f s — same utterance.",
                    len(hold.trailing) * self._chunk_s)
        return hold.chunks + hold.trailing

    def poll(self, now: float | None = None) -> TurnCommit | None:
        """Return a commit once the turn is decided, else None (keep waiting).

        Args:
            now: perf_counter() time; defaults to the current time.
        """
        hold = self._hold
        if hold is None:
            return None
        now = time.perf_counter() if now is None else now
        waited_s = max(len(hold.trailing) * self._chunk_s, now - hold.end_t)
        probability: float | None = None
        decision: str | None = None
        if hold.future.done():
            try:
                probability, self._detect_ms = hold.future.result()
            except Exception:  # noqa: BLE001 — any detector failure must not stall the turn
                logger.exception("Turn detector failed — ending the turn on silence.")
                decision = "error"
            else:
                if probability >= self._threshold:
                    decision = "complete"
        if decision is None and waited_s >= self._hold_limit_s:
            decision = "timeout"
        if decision is None:
            return None
        self._hold = None
        commit = TurnCommit(
            chunks=hold.chunks,
            end_t=hold.end_t,
            decision=decision,
            probability=probability,
            detect_ms=self._detect_ms if probability is not None else None,
            wait_ms=waited_s * 1000,
            resumes=self._resumes,
        )
        self._resumes = 0
        self._detect_ms = None
        logger.info("Turn: %s (p=%s, held %.0f ms, %d resume(s)).", decision,
                    "-" if probability is None else f"{probability:.2f}",
                    commit.wait_ms, commit.resumes)
        return commit

    def cancel(self) -> None:
        """Drop any hold (session ending)."""
        if self._hold is not None:
            self._hold.future.cancel()
        self._hold = None
        self._resumes = 0
