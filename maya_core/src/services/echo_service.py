"""
echo_service.py — Keep Maya from hearing herself.

On laptop speakers the microphone picks up Maya's own voice. Before this, the
VAD took that echo for the user: in session cfaa0397 (2026-12-21) Maya
interrupted herself 0.2-1 s after she started speaking, three turns in a row.

Three parts, all fed by what Maya is playing:

  PlaybackReference  What the speaker is playing and when (perf_counter
                     clock), at 16 kHz. Filled by AudioService when TTS audio
                     is queued; cut short when playback is cleared (barge-in).
  EchoCanceller      Per WebSocket session: removes that reference from the
                     mic stream before VAD, Smart Turn and STT see it.
                     Real: WebRTC AEC3 (livekit's AudioProcessingModule, CPU,
                     prebuilt wheels). Mock: pass-through.
  SpokenLog          The text Maya recently spoke, so a transcript of her own
                     words that got past the canceller can be recognised.

Alignment: the reference is placed on the clock by the playback schedule
(start = when the previous audio ends, or now); mic chunks are placed by
arrival time, smoothed as a steady 16 kHz stream. The remaining offset
(device output + input latency, ~50-300 ms) is found by AEC3's own delay
estimator. Offline check (2026-12-21, Kokoro speech, simulated room echo):
29-36 dB echo reduction with the delay unknown (150 ms and 400 ms); Silero
no longer triggered on the echo after the first second, and still detected a
user talking over it within 0.2 s.
"""

from __future__ import annotations

import difflib
import logging
import re
import threading
import time
from collections import deque
from typing import Callable, Protocol

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
# AEC3 works on 10 ms frames.
FRAME_SAMPLES = SAMPLE_RATE // 100
# Reference audio older than this is dropped (a reply never needs more).
REFERENCE_KEEP_S = 60.0
# If a mic chunk arrives this far from where the steady 16 kHz stream says
# it should, the mic clock is re-anchored (a stall or a burst of chunks).
MIC_REANCHOR_S = 0.2

_WORD_RE = re.compile(r"[a-z0-9']+")


def _resample(audio: np.ndarray, rate: int) -> np.ndarray:
    """Linear resample to 16 kHz (adequate for an echo reference)."""
    audio = np.asarray(audio, dtype=np.float32)
    if rate == SAMPLE_RATE or audio.size == 0:
        return audio.copy()
    n_out = int(round(audio.size * SAMPLE_RATE / rate))
    src_t = np.arange(audio.size) / rate
    dst_t = np.arange(n_out) / SAMPLE_RATE
    return np.interp(dst_t, src_t, audio).astype(np.float32)


class PlaybackReference:
    """What the speaker is playing, on the perf_counter clock, at 16 kHz.

    Thread-safe: written from the TTS worker thread (via AudioService), read
    from the event loop.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # (start_t, samples at 16 kHz), in start order; segments never overlap.
        self._segments: deque[tuple[float, np.ndarray]] = deque()

    def add(self, audio: np.ndarray, rate: int, start_t: float) -> None:
        """Record that `audio` (at `rate` Hz) starts playing at `start_t`."""
        samples = _resample(audio, rate)
        if samples.size == 0:
            return
        with self._lock:
            self._segments.append((start_t, samples))
            cutoff = start_t - REFERENCE_KEEP_S
            while self._segments and \
                    self._segments[0][0] + self._segments[0][1].size / SAMPLE_RATE < cutoff:
                self._segments.popleft()

    def clear_from(self, t: float) -> None:
        """Playback was stopped at `t`: drop everything scheduled after it."""
        with self._lock:
            kept: deque[tuple[float, np.ndarray]] = deque()
            for start, samples in self._segments:
                if start >= t:
                    continue
                n = int((t - start) * SAMPLE_RATE)
                kept.append((start, samples[:n] if n < samples.size else samples))
            self._segments = kept

    def read(self, t0: float, n: int) -> np.ndarray:
        """Reference samples for [t0, t0 + n / 16 kHz); zeros where silent."""
        out = np.zeros(n, dtype=np.float32)
        t1 = t0 + n / SAMPLE_RATE
        with self._lock:
            for start, samples in self._segments:
                end = start + samples.size / SAMPLE_RATE
                if end <= t0 or start >= t1:
                    continue
                src0 = max(0, int(round((t0 - start) * SAMPLE_RATE)))
                dst0 = max(0, int(round((start - t0) * SAMPLE_RATE)))
                k = min(n - dst0, samples.size - src0)
                if k > 0:
                    out[dst0:dst0 + k] = samples[src0:src0 + k]
        return out


class EchoCanceller(Protocol):
    """Removes Maya's own playback from the mic stream (one per session)."""

    def process(self, chunk: np.ndarray, arrival_t: float) -> np.ndarray:
        """Return the chunk with the echo removed (same length, float32)."""
        ...

    def close(self) -> None:
        """Release native resources."""
        ...


class PassthroughEchoCanceller:
    """Mock: returns the mic audio unchanged. Counts calls for tests."""

    def __init__(self) -> None:
        self.calls = 0

    def process(self, chunk: np.ndarray, arrival_t: float) -> np.ndarray:
        """Return `chunk` unchanged."""
        self.calls += 1
        return chunk

    def close(self) -> None:
        """Nothing to release."""


class _MicClock:
    """Maps mic samples to perf_counter time as a steady 16 kHz stream."""

    def __init__(self) -> None:
        self._anchor_t: float | None = None
        self._samples = 0  # samples since the anchor
        self.reanchors = 0

    def place(self, n: int, arrival_t: float) -> float:
        """Return the time of the first sample of an n-sample chunk."""
        if self._anchor_t is None:
            self._anchor_t, self._samples = arrival_t - n / SAMPLE_RATE, 0
        expected_end = self._anchor_t + (self._samples + n) / SAMPLE_RATE
        if abs(arrival_t - expected_end) > MIC_REANCHOR_S:
            self._anchor_t, self._samples = arrival_t - n / SAMPLE_RATE, 0
            self.reanchors += 1
        t = self._anchor_t + self._samples / SAMPLE_RATE
        self._samples += n
        return t


class WebRtcEchoCanceller:
    """WebRTC AEC3 via livekit's AudioProcessingModule (CPU).

    Processes 10 ms frames; returns exactly one chunk out per chunk in, one
    frame (10 ms) late. Not thread-safe: use from the session's event loop.
    """

    def __init__(self, reference: PlaybackReference) -> None:
        """
        Args:
            reference: Shared playback reference (filled by AudioService).

        Raises:
            ImportError: If livekit is not installed.
        """
        from livekit import rtc  # noqa: PLC0415 — optional dependency

        self._rtc = rtc
        self._apm = rtc.AudioProcessingModule(
            echo_cancellation=True,
            noise_suppression=False,  # the browser already suppresses noise
            high_pass_filter=True,
            auto_gain_control=False,
        )
        self._reference = reference
        self._clock = _MicClock()
        self._in = np.zeros(0, dtype=np.float32)
        self._in_t: float | None = None  # time of self._in[0]
        # One frame of priming so a full chunk is always ready to return.
        self._out = np.zeros(FRAME_SAMPLES, dtype=np.float32)
        # Optional diagnostics hook, called per 10 ms frame with
        # (raw mic, reference as fed to AEC3, cleaned mic).
        self.tap: Callable[[np.ndarray, np.ndarray, np.ndarray], None] | None = None

    def _frame(self, samples: np.ndarray) -> object:
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
        return self._rtc.AudioFrame(pcm.tobytes(), SAMPLE_RATE, 1, FRAME_SAMPLES)

    def process(self, chunk: np.ndarray, arrival_t: float) -> np.ndarray:
        """Cancel the echo in one mic chunk (any length) and return as many samples."""
        n = chunk.size
        t = self._clock.place(n, arrival_t)
        if self._in.size == 0:
            self._in_t = t
        self._in = np.concatenate([self._in, chunk.astype(np.float32, copy=False)])
        done: list[np.ndarray] = []
        while self._in.size >= FRAME_SAMPLES:
            mic = self._in[:FRAME_SAMPLES]
            ref = self._reference.read(self._in_t, FRAME_SAMPLES)
            self._apm.process_reverse_stream(self._frame(ref))
            frame = self._frame(mic)
            self._apm.set_stream_delay_ms(0)  # AEC3 estimates the delay itself
            self._apm.process_stream(frame)
            cleaned = np.frombuffer(bytes(frame.data), dtype=np.int16).astype(np.float32) / 32767.0
            done.append(cleaned)
            if self.tap is not None:
                self.tap(mic, ref, cleaned)
            self._in = self._in[FRAME_SAMPLES:]
            self._in_t += FRAME_SAMPLES / SAMPLE_RATE
        if done:
            self._out = np.concatenate([self._out, *done])
        if self._out.size < n:  # only if called with growing chunk sizes
            self._out = np.concatenate([np.zeros(n - self._out.size, dtype=np.float32), self._out])
        result, self._out = self._out[:n], self._out[n:]
        return result

    @property
    def reanchors(self) -> int:
        """Times the mic clock was re-anchored (stalls or bursts)."""
        return self._clock.reanchors

    def close(self) -> None:
        """Drop the native processor."""
        self._apm = None


def create_echo_canceller(enabled: bool, reference: PlaybackReference) -> EchoCanceller | None:
    """Return a WebRTC echo canceller, or None if disabled or unavailable.

    Args:
        enabled: MAYA_ECHO_CANCEL setting.
        reference: Shared playback reference.
    """
    if not enabled:
        return None
    try:
        return WebRtcEchoCanceller(reference)
    except ImportError:
        logger.warning("Echo cancellation unavailable (pip install livekit). "
                       "Maya may hear herself on speakers.")
        return None
    except Exception:
        logger.exception("Echo canceller failed to start — continuing without it.")
        return None


class SpokenLog:
    """What Maya recently said, to recognise her own words in a transcript.

    Thread-safe: written from the TTS worker thread, read from the event loop.
    """

    def __init__(self, window_s: float = 30.0) -> None:
        """
        Args:
            window_s: How long spoken text stays relevant.
        """
        self._window_s = window_s
        self._lock = threading.Lock()
        self._items: deque[tuple[float, str]] = deque()

    def add(self, text: str, t: float | None = None) -> None:
        """Record a sentence Maya is about to speak."""
        t = time.perf_counter() if t is None else t
        with self._lock:
            self._items.append((t, text))
            while self._items and self._items[0][0] < t - self._window_s:
                self._items.popleft()

    def recent_words(self, now: float | None = None) -> list[str]:
        """Words Maya spoke within the window, in order."""
        now = time.perf_counter() if now is None else now
        with self._lock:
            texts = [x for t, x in self._items if t >= now - self._window_s]
        return _WORD_RE.findall(" ".join(texts).lower())


# Whole transcripts Whisper invents on noise and faint echo. Session cf15979c:
# a "Thank you." heard while Maya spoke scored no_speech_prob 0.30 in the real
# room, so the score filter alone let it cut her off. Only applied to sounds
# heard while she is speaking: thanking her mid-sentence is not an interruption,
# and a "Thank you." after she finishes is still answered.
WHISPER_STOCK_PHRASES = frozenset({
    "thank you",
    "thank you very much",
    "thank you so much",
    "thanks",
    "thanks for watching",
    "thank you for watching",
    "you",
    "bye",
    "bye bye",
})


def is_whisper_stock_phrase(transcript: str) -> bool:
    """True if the whole transcript is one of Whisper's stock invented phrases.

    Args:
        transcript: Text from STT.

    Returns:
        True when, ignoring case and punctuation, it matches a stock phrase.
    """
    return " ".join(_WORD_RE.findall(transcript.lower())) in WHISPER_STOCK_PHRASES


def echo_overlap(transcript: str, spoken_words: list[str]) -> float:
    """Fraction of the transcript's words found, in order, in what Maya said.

    1.0 = the transcript is entirely a run of Maya's own words (echo).
    """
    words = _WORD_RE.findall(transcript.lower())
    if not words or not spoken_words:
        return 0.0
    matcher = difflib.SequenceMatcher(a=words, b=spoken_words, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    return matched / len(words)
