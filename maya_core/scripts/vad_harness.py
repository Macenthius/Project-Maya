"""
vad_harness.py — Tune Silero VAD on your own voice and room noise.

Replays recordings of what the server actually received (browser audio after
echo cancellation / noise suppression) through Silero VAD in the same 512-sample
chunks the server uses, for a grid of thresholds and end-of-speech silences,
and scores each setting against a reference made from Whisper word timestamps.

How to use (see docs/VAD_TUNING.md):
  1. Record:  set MAYA_RECORD_INPUT=1, start Maya, talk for 5-10 minutes as you
     normally would, with some quiet stretches (just sit with your usual
     background noise). Files land in logs/recordings/.
  2. Analyse: python maya_core/scripts/vad_harness.py
  3. Apply:   python maya_core/scripts/vad_harness.py --write   (updates .env)

Why offline replay instead of live looping: Silero's VADIterator is a pure
function of the chunk sequence, so replaying the file chunk-by-chunk gives
exactly the events the live server would produce, just faster. Speech
probabilities are computed once per model; every threshold/silence setting is
then replayed through that version's real VADIterator class.

Reference ("ground truth"): faster-whisper word timestamps. Words = speech;
everything else = background. A word ending in . ? ! ends a sentence; any
other gap between words is a mid-sentence pause. Whisper timestamps are
approximate (~0.1-0.2 s), so treat small differences between settings as noise.

Privacy: the word cache (<recording>.words.json) stores only times and a
sentence-end flag, never the words themselves. Nothing leaves this machine.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import wave
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RECORDINGS = REPO_ROOT / "logs" / "recordings"
DEFAULT_ENV = REPO_ROOT / ".env"

SAMPLE_RATE = 16_000
CHUNK = 512  # samples per chunk, as sent by the browser AudioWorklet (32 ms)
CHUNK_S = CHUNK / SAMPLE_RATE

THRESHOLDS = [round(0.20 + 0.05 * i, 2) for i in range(14)]  # 0.20 … 0.85
SILENCES_MS = [300, 500, 700, 900, 1200]
BASELINE_SILENCE_MS = 500  # silence used while sweeping thresholds
RECALL_TARGET = 0.95  # a threshold must still hear this share of your words
RECALL_TIE = 0.01  # recalls this close count as equal when breaking ties
WORD_PAD_S = 0.10  # reference speech region = word ± pad
WORD_MERGE_GAP_S = 0.30  # gaps shorter than this between words count as speech
RESUME_WINDOW_S = 3.0  # speech resuming within this = same turn (mid-sentence)
MIN_WORD_PROB = 0.20  # drop Whisper words below this probability (hallucinations)
MAX_NO_SPEECH_PROB = 0.60  # drop Whisper segments Whisper itself thinks are silence
SENTENCE_END = (".", "?", "!", "…")
FRAME_S = 0.010  # energy frame for trimming Whisper word times
NOISE_FLOOR_PERCENTILE = 10  # quietest 10% of frames = room noise
ENERGY_OVER_FLOOR = 3.0  # ~10 dB above the noise floor counts as sound
WORDS_CACHE_VERSION = 1


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Word:
    """One reference word: times in seconds, and whether it ends a sentence."""

    start: float
    end: float
    final: bool


@dataclass(frozen=True)
class Segment:
    """One VAD speech segment, as the server would see it."""

    start: float  # reported start (seconds, includes Silero's speech pad)
    end: float  # reported end (seconds)
    decided: float  # when the "end" event fired = when the server reacts


@dataclass(frozen=True)
class Score:
    """How one VAD setting did on one recording set."""

    recall: float  # share of word time inside VAD speech
    false_starts: int  # segments with no reference speech in them (noise)
    mid_sentence_ends: int  # "end" fired inside a sentence that then continued
    end_delay_p50: float | None  # sentence end → "end" event, seconds
    segments: int
    noise_minutes: float  # minutes without reference speech

    @property
    def false_starts_per_min(self) -> float:
        """False starts per minute of non-speech."""
        return self.false_starts / self.noise_minutes if self.noise_minutes > 0 else 0.0


# ---------------------------------------------------------------------------
# Audio + reference
# ---------------------------------------------------------------------------

def load_wav(path: Path) -> np.ndarray:
    """Read a 16 kHz mono int16 WAV (as written by src/recording.py) as float32."""
    with wave.open(str(path), "rb") as wav:
        if wav.getframerate() != SAMPLE_RATE or wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError(f"{path.name}: expected 16 kHz mono int16 WAV")
        raw = wav.readframes(wav.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0


def words_from_segments(segments: Iterable[Any]) -> list[Word]:
    """Convert faster-whisper segments (with word timestamps) to Words.

    Drops likely hallucinations: segments Whisper marks as no-speech and
    words with very low probability.
    """
    words: list[Word] = []
    for seg in segments:
        if getattr(seg, "no_speech_prob", 0.0) > MAX_NO_SPEECH_PROB:
            continue
        for w in seg.words or []:
            if w.probability < MIN_WORD_PROB:
                continue
            text = w.word.strip()
            words.append(Word(float(w.start), float(w.end), text.endswith(SENTENCE_END)))
    return words


def reference_words(path: Path, audio: np.ndarray, stt_model: str, refresh: bool) -> list[Word]:
    """Whisper word timestamps for a recording, cached next to it (no text stored)."""
    cache = path.with_suffix(".words.json")
    if cache.is_file() and not refresh:
        data = json.loads(cache.read_text(encoding="utf-8"))
        if data.get("version") == WORDS_CACHE_VERSION and data.get("model") == stt_model:
            return [Word(s, e, bool(f)) for s, e, f in data["words"]]

    from faster_whisper import WhisperModel  # noqa: PLC0415 — heavy, only when needed

    print(f"  transcribing {path.name} with faster-whisper '{stt_model}' (word timestamps)...")
    model = WhisperModel(stt_model, device="cpu", compute_type="int8")
    segments, _info = model.transcribe(
        audio,
        language="en",
        word_timestamps=True,
        vad_filter=False,  # Whisper's own filter IS Silero: it would bias the reference
        condition_on_previous_text=False,  # fewer runaway hallucinations in noise
    )
    words = words_from_segments(segments)
    cache.write_text(
        json.dumps({
            "version": WORDS_CACHE_VERSION,
            "model": stt_model,
            "words": [[round(w.start, 3), round(w.end, 3), w.final] for w in words],
        }),
        encoding="utf-8",
    )
    return words


def refine_words(words: Sequence[Word], audio: np.ndarray) -> list[Word]:
    """Trim each word to the frames that actually carry sound.

    Whisper word timestamps stretch into neighbouring silence (a word before a
    pause can swallow the whole pause), which would make every VAD look deaf.
    Each word is cut to the first/last 10 ms frame inside it whose RMS is
    ENERGY_OVER_FLOOR above the recording's noise floor; words with no such
    frame are dropped. This uses only energy, so it does not favour Silero.
    """
    hop = int(SAMPLE_RATE * FRAME_S)
    n = audio.size // hop
    if n == 0:
        return []
    rms = np.sqrt(np.mean(audio[:n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1))
    floor = max(float(np.percentile(rms, NOISE_FLOOR_PERCENTILE)), 1e-5)
    loud = rms > floor * ENERGY_OVER_FLOOR
    refined: list[Word] = []
    for w in words:
        lo, hi = int(w.start / FRAME_S), min(n, math.ceil(w.end / FRAME_S))
        idx = np.flatnonzero(loud[lo:hi])
        if idx.size:
            refined.append(Word((lo + idx[0]) * FRAME_S, (lo + idx[-1] + 1) * FRAME_S, w.final))
    return refined


def speech_regions(words: Sequence[Word]) -> list[tuple[float, float]]:
    """Merge padded word spans into reference speech regions (seconds)."""
    regions: list[tuple[float, float]] = []
    for w in sorted(words, key=lambda w: w.start):
        start, end = max(0.0, w.start - WORD_PAD_S), w.end + WORD_PAD_S
        if regions and start - regions[-1][1] < WORD_MERGE_GAP_S:
            regions[-1] = (regions[-1][0], max(regions[-1][1], end))
        else:
            regions.append((start, end))
    return regions


def mid_sentence_pauses(words: Sequence[Word], min_pause_s: float = 0.15) -> list[float]:
    """Gaps between words inside a sentence (previous word not sentence-final)."""
    pauses = []
    ordered = sorted(words, key=lambda w: w.start)
    for prev, nxt in zip(ordered, ordered[1:]):
        gap = nxt.start - prev.end
        if not prev.final and min_pause_s <= gap < RESUME_WINDOW_S:
            pauses.append(gap)
    return pauses


# ---------------------------------------------------------------------------
# VAD: probabilities once, then replay through the real VADIterator
# ---------------------------------------------------------------------------

class _ReplayModel:
    """Stands in for the Silero model: returns precomputed probabilities in order."""

    def __init__(self, probs: np.ndarray) -> None:
        self._probs = probs
        self._i = 0

    def reset_states(self) -> None:
        """Called by VADIterator on construction; restart the sequence."""
        self._i = 0

    def __call__(self, _x: Any, _sr: int) -> "_ReplayModel._Prob":
        prob = float(self._probs[self._i])
        self._i += 1
        return _ReplayModel._Prob(prob)

    class _Prob:
        """Mimics a 0-d tensor's .item()."""

        def __init__(self, value: float) -> None:
            self._value = value

        def item(self) -> float:
            return self._value


def compute_probs(model: Any, audio: np.ndarray) -> np.ndarray:
    """Silero speech probability for each full 512-sample chunk, in order (stateful)."""
    import torch  # noqa: PLC0415

    model.reset_states()
    n = audio.size // CHUNK
    probs = np.empty(n, dtype=np.float32)
    with torch.no_grad():
        for i in range(n):
            chunk = torch.from_numpy(audio[i * CHUNK:(i + 1) * CHUNK].copy())
            probs[i] = model(chunk, SAMPLE_RATE).item()
    return probs


def replay(
    probs: np.ndarray,
    iterator_cls: Callable[..., Any],
    threshold: float,
    min_silence_ms: int,
    chunk_input: Any,
) -> list[Segment]:
    """Run VADIterator over precomputed probabilities; return speech segments.

    Args:
        probs: Per-chunk speech probabilities from compute_probs().
        iterator_cls: The VADIterator class of the Silero version under test.
        threshold: Speech threshold.
        min_silence_ms: Silence that ends a segment.
        chunk_input: A 512-sample tensor passed as `x` (only its length is used).
    """
    it = iterator_cls(
        _ReplayModel(probs),
        threshold=threshold,
        sampling_rate=SAMPLE_RATE,
        min_silence_duration_ms=min_silence_ms,
    )
    segments: list[Segment] = []
    open_start: float | None = None
    for i in range(probs.size):
        event = it(chunk_input)
        if not event:
            continue
        if "start" in event:
            open_start = event["start"] / SAMPLE_RATE
        elif "end" in event and open_start is not None:
            segments.append(Segment(open_start, event["end"] / SAMPLE_RATE, (i + 1) * CHUNK_S))
            open_start = None
    if open_start is not None:  # still speaking when the recording ended
        end = probs.size * CHUNK_S
        segments.append(Segment(open_start, end, end))
    return segments


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _overlap(a: tuple[float, float], b: tuple[float, float]) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def score(segments: Sequence[Segment], words: Sequence[Word], duration_s: float) -> Score:
    """Score VAD segments against reference words for one recording."""
    regions = speech_regions(words)
    spans = [(s.start, s.end) for s in segments]

    word_time = sum(w.end - w.start for w in words)
    covered = sum(_overlap((w.start, w.end), sp) for w in words for sp in spans)
    recall = covered / word_time if word_time > 0 else 1.0

    false_starts = sum(1 for sp in spans if all(_overlap(sp, r) == 0 for r in regions))

    ordered = sorted(words, key=lambda w: w.start)
    mid_ends = 0
    delays: list[float] = []
    for seg in segments:
        before = [w for w in ordered if w.end <= seg.decided]
        after = [w for w in ordered if w.start >= seg.decided]
        if not before:
            continue
        last = before[-1]
        resumes = bool(after) and after[0].start - last.end < RESUME_WINDOW_S
        if resumes and not last.final:
            mid_ends += 1  # would have answered in the middle of a sentence
        elif last.final:
            delays.append(seg.decided - last.end)

    region_time = sum(e - s for s, e in regions)
    return Score(
        recall=recall,
        false_starts=false_starts,
        mid_sentence_ends=mid_ends,
        end_delay_p50=float(np.median(delays)) if delays else None,
        segments=len(segments),
        noise_minutes=max(0.0, duration_s - region_time) / 60.0,
    )


def combine(scores: Sequence[Score], weights: Sequence[float]) -> Score:
    """Combine per-recording scores (recall weighted by speech time)."""
    total_w = sum(weights) or 1.0
    delays = [s.end_delay_p50 for s in scores if s.end_delay_p50 is not None]
    return Score(
        recall=sum(s.recall * w for s, w in zip(scores, weights)) / total_w,
        false_starts=sum(s.false_starts for s in scores),
        mid_sentence_ends=sum(s.mid_sentence_ends for s in scores),
        end_delay_p50=float(np.median(delays)) if delays else None,
        segments=sum(s.segments for s in scores),
        noise_minutes=sum(s.noise_minutes for s in scores),
    )


def choose_threshold(results: dict[float, Score]) -> float:
    """Highest-quality threshold: hears ≥ RECALL_TARGET of words, fewest mistakes.

    Mistakes = false starts (noise taken for speech) + mid-sentence ends.
    Among the thresholds with the fewest mistakes, the highest one whose recall
    is within RECALL_TIE of the best wins: equal results on this recording
    should leave the most margin against noise it did not contain. If no
    threshold reaches the target, the best recall wins (the reference may
    contain hallucinated words).
    """
    eligible = {t: s for t, s in results.items() if s.recall >= RECALL_TARGET}
    if not eligible:
        return max(results, key=lambda t: (results[t].recall, -t))
    fewest = min(s.false_starts + s.mid_sentence_ends for s in eligible.values())
    tied = {t: s for t, s in eligible.items() if s.false_starts + s.mid_sentence_ends == fewest}
    best_recall = max(s.recall for s in tied.values())
    return max(t for t, s in tied.items() if s.recall >= best_recall - RECALL_TIE)


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile (q in 0..100), or None for no data."""
    return float(np.percentile(values, q)) if values else None


# ---------------------------------------------------------------------------
# .env writing
# ---------------------------------------------------------------------------

def update_env_file(path: Path, values: dict[str, str], comment: str) -> None:
    """Set `values` in a KEY=VALUE file, keeping every other line as it was."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    remaining = dict(values)
    out: list[str] = []
    for line in lines:
        key = line.split("=", 1)[0].strip() if "=" in line and not line.lstrip().startswith("#") else None
        if key in remaining:
            out.append(f"{key}={remaining.pop(key)}")
        else:
            out.append(line)
    if remaining:
        out.append(f"# {comment}")
        out.extend(f"{k}={v}" for k, v in remaining.items())
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Silero versions
# ---------------------------------------------------------------------------

def load_silero_versions() -> list[tuple[str, Any, Any]]:
    """(label, model, VADIterator class) for each Silero version available.

    6.3 comes from the pinned pip package (what the server runs). 6.2.1 is the
    old torch.hub cache, if this machine still has it, for comparison.
    """
    import torch  # noqa: PLC0415
    import silero_vad  # noqa: PLC0415

    versions = [("6.3 (pip, in use)", silero_vad.load_silero_vad(onnx=False), silero_vad.VADIterator)]
    hub = Path(torch.hub.get_dir()) / "snakers4_silero-vad_master" / "src" / "silero_vad"
    if (hub / "utils_vad.py").is_file() and (hub / "data" / "silero_vad.jit").is_file():
        spec = importlib.util.spec_from_file_location("silero_hub_utils_vad", hub / "utils_vad.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model = torch.jit.load(str(hub / "data" / "silero_vad.jit"))
        model.eval()
        versions.append(("6.2.1 (old torch.hub)", model, module.VADIterator))
    return versions


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _fmt(v: float | None, spec: str = ".2f") -> str:
    return "-" if v is None else format(v, spec)


def main() -> int:
    """Entry point. Returns a process exit code."""
    parser = argparse.ArgumentParser(description="Tune Silero VAD on recorded session audio.")
    parser.add_argument("recordings", nargs="*", type=Path,
                        help=f"WAV files (default: all in {DEFAULT_RECORDINGS})")
    parser.add_argument("--write", action="store_true", help="save the chosen values to .env")
    parser.add_argument("--env", type=Path, default=DEFAULT_ENV, help="env file to update")
    parser.add_argument("--stt-model", default="small", help="faster-whisper model for the reference")
    parser.add_argument("--refresh", action="store_true", help="re-transcribe, ignore word caches")
    args = parser.parse_args()

    files = args.recordings or sorted(DEFAULT_RECORDINGS.glob("*.wav"))
    if not files:
        print(f"No recordings. Set MAYA_RECORD_INPUT=1, talk to Maya, then re-run. ({DEFAULT_RECORDINGS})")
        return 1

    print(f"VAD harness - {len(files)} recording(s)")
    data: list[tuple[np.ndarray, list[Word]]] = []
    for path in files:
        audio = load_wav(path)
        words = refine_words(reference_words(path, audio, args.stt_model, args.refresh), audio)
        data.append((audio, words))
        print(f"  {path.name}: {audio.size / SAMPLE_RATE / 60:.1f} min, {len(words)} words")
    total_min = sum(a.size for a, _ in data) / SAMPLE_RATE / 60
    weights = [sum(w.end - w.start for w in words) for _, words in data]
    if sum(weights) == 0:
        print("No speech found by Whisper in the recordings - nothing to tune against.")
        return 1

    import torch  # noqa: PLC0415

    chunk_input = torch.zeros(CHUNK)
    best: dict[str, tuple[float, Score, dict[int, Score]]] = {}
    for label, model, iterator_cls in load_silero_versions():
        probs = [compute_probs(model, audio) for audio, _ in data]

        def run(threshold: float, silence: int) -> Score:
            scores = [
                score(replay(p, iterator_cls, threshold, silence, chunk_input), words, audio.size / SAMPLE_RATE)
                for p, (audio, words) in zip(probs, data)
            ]
            return combine(scores, weights)

        by_threshold = {t: run(t, BASELINE_SILENCE_MS) for t in THRESHOLDS}
        chosen = choose_threshold(by_threshold)
        by_silence = {ms: run(chosen, ms) for ms in SILENCES_MS}
        best[label] = (chosen, by_threshold[chosen], by_silence)

        print(f"\nSilero {label} - threshold sweep (silence {BASELINE_SILENCE_MS} ms, {total_min:.1f} min audio)")
        print(f"  {'thresh':>6} {'recall':>7} {'false/min':>9} {'mid-sent':>8} {'end delay':>9} {'segs':>5}")
        for t, s in by_threshold.items():
            mark = "  <- chosen" if t == chosen else ""
            print(f"  {t:>6.2f} {s.recall:>7.3f} {s.false_starts_per_min:>9.2f} {s.mid_sentence_ends:>8d} "
                  f"{_fmt(s.end_delay_p50):>8}s {s.segments:>5d}{mark}")
        print(f"  silence sweep at threshold {chosen:.2f}:")
        for ms, s in by_silence.items():
            print(f"    {ms:>5} ms: mid-sentence ends {s.mid_sentence_ends:>3d}, end delay p50 "
                  f"{_fmt(s.end_delay_p50)} s")

    pauses = [p for _, words in data for p in mid_sentence_pauses(words)]
    p90, p95 = percentile(pauses, 90), percentile(pauses, 95)
    print(f"\nYour mid-sentence pauses (>=150 ms): n={len(pauses)}, p50={_fmt(percentile(pauses, 50))} s, "
          f"p90={_fmt(p90)} s, p95={_fmt(p95)} s, max={_fmt(max(pauses) if pauses else None)} s")

    in_use = next(label for label in best if "in use" in label)
    threshold = best[in_use][0]
    values = {"MAYA_VAD_THRESHOLD": f"{threshold:.2f}"}
    print(f"\nRecommendation (Silero {in_use}): MAYA_VAD_THRESHOLD={threshold:.2f}")
    if len(best) > 1:
        for label, (t, s, _) in best.items():
            print(f"  {label}: best threshold {t:.2f} -> recall {s.recall:.3f}, "
                  f"false starts {s.false_starts_per_min:.2f}/min, mid-sentence ends {s.mid_sentence_ends}")

    if args.write:
        comment = (f"VAD tuned by vad_harness.py on {date.today().isoformat()} "
                   f"({len(files)} recording(s), {total_min:.1f} min)")
        update_env_file(args.env, values, comment)
        print(f"Wrote {', '.join(f'{k}={v}' for k, v in values.items())} to {args.env}")
        print("Restart the server to apply.")
    else:
        print("Dry run - add --write to save to .env.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
