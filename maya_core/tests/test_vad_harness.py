"""
test_vad_harness.py — Pure-logic tests for scripts/vad_harness.py.

No models are loaded: probabilities and words are synthetic. One test replays
probabilities through the real silero_vad 6.3 VADIterator (skipped when the
package or torch is unavailable) to check the replay trick matches its API.
"""

import importlib.util
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "vad_harness.py"
_spec = importlib.util.spec_from_file_location("vad_harness", _SCRIPT)
harness = importlib.util.module_from_spec(_spec)
sys.modules["vad_harness"] = harness  # dataclasses resolve their module by name
_spec.loader.exec_module(harness)

Word = harness.Word
Segment = harness.Segment


def _chunks(seconds: float) -> int:
    return round(seconds / harness.CHUNK_S)


class _FakeIterator:
    """Minimal stand-in for Silero's VADIterator (threshold + min silence only)."""

    def __init__(self, model, threshold, sampling_rate, min_silence_duration_ms):
        model.reset_states()
        self.model, self.threshold = model, threshold
        self.min_silence = min_silence_duration_ms * sampling_rate // 1000
        self.sample, self.triggered, self.temp_end = 0, False, 0

    def __call__(self, x):
        self.sample += harness.CHUNK
        p = self.model(x, harness.SAMPLE_RATE).item()
        if p >= self.threshold:
            self.temp_end = 0
            if not self.triggered:
                self.triggered = True
                return {"start": self.sample - harness.CHUNK}
            return None
        if self.triggered:
            self.temp_end = self.temp_end or self.sample
            if self.sample - self.temp_end >= self.min_silence:
                self.triggered = False
                return {"end": self.temp_end}
        return None


class TestReference:
    def test_words_from_segments_filters_and_flags(self):
        w = lambda text, s, e, p=0.9: SimpleNamespace(word=text, start=s, end=e, probability=p)
        segs = [
            SimpleNamespace(no_speech_prob=0.1, words=[w(" so", 0.0, 0.2), w(" done.", 0.3, 0.6),
                                                       w(" uh", 0.7, 0.8, p=0.05)]),
            SimpleNamespace(no_speech_prob=0.9, words=[w(" ghost", 2.0, 2.2)]),
        ]
        assert harness.words_from_segments(segs) == [Word(0.0, 0.2, False), Word(0.3, 0.6, True)]

    def test_refine_trims_word_stretched_over_silence(self):
        rng = np.random.default_rng(0)
        audio = (rng.standard_normal(16000 * 4) * 0.002).astype(np.float32)  # room noise
        audio[16000:24000] += 0.3 * np.sin(np.arange(8000) * 0.2).astype(np.float32)  # 1.0-1.5 s
        stretched = [Word(0.8, 3.0, True), Word(3.2, 3.6, False)]  # 2nd word is only noise
        refined = harness.refine_words(stretched, audio)
        assert len(refined) == 1
        assert refined[0].start == pytest.approx(1.0, abs=0.02)
        assert refined[0].end == pytest.approx(1.5, abs=0.02)
        assert refined[0].final

    def test_speech_regions_merge_close_words(self):
        words = [Word(1.0, 1.2, False), Word(1.3, 1.5, True), Word(4.0, 4.5, True)]
        regions = harness.speech_regions(words)
        assert len(regions) == 2
        assert regions[0] == pytest.approx((0.9, 1.6))

    def test_mid_sentence_pauses_skip_sentence_ends(self):
        words = [Word(0.0, 0.5, False), Word(1.2, 1.5, True), Word(2.5, 3.0, False), Word(3.1, 3.4, True)]
        # 0.7 s after a non-final word counts; 1.0 s after "." does not; 0.1 s is too short.
        assert harness.mid_sentence_pauses(words) == pytest.approx([0.7])


class TestReplay:
    def test_replay_returns_segments_with_decision_time(self):
        probs = np.array([0.0] * 10 + [0.9] * 20 + [0.0] * 30, dtype=np.float32)
        segs = harness.replay(probs, _FakeIterator, 0.5, 300, chunk_input=None)
        assert len(segs) == 1
        assert segs[0].start == pytest.approx(10 * harness.CHUNK_S)
        assert segs[0].decided > segs[0].end  # end is reported after the silence elapses

    def test_open_segment_closed_at_end_of_recording(self):
        probs = np.array([0.0] * 5 + [0.9] * 5, dtype=np.float32)
        segs = harness.replay(probs, _FakeIterator, 0.5, 300, chunk_input=None)
        assert segs[-1].end == pytest.approx(10 * harness.CHUNK_S)

    def test_replay_through_real_silero_iterator(self):
        torch = sys.modules.get("torch")
        if torch is None or not isinstance(torch, type(sys)):
            pytest.skip("torch is mocked in this run (conftest); real check runs standalone")
        silero_vad = pytest.importorskip("silero_vad")
        probs = np.array([0.0] * 10 + [0.9] * 20 + [0.0] * 30, dtype=np.float32)
        segs = harness.replay(probs, silero_vad.VADIterator, 0.5, 300, torch.zeros(harness.CHUNK))
        assert len(segs) == 1
        assert 0.25 < segs[0].start < 0.35  # chunk 10 = 0.32 s, minus Silero's 30 ms pad
        assert 0.9 < segs[0].end < 1.0  # speech stops at 0.96 s


class TestScore:
    WORDS = [Word(1.0, 1.4, False), Word(2.4, 2.8, True), Word(6.0, 6.5, True)]

    def test_perfect_segments(self):
        segs = [Segment(0.9, 2.9, 3.4), Segment(5.9, 6.6, 7.1)]
        s = harness.score(segs, self.WORDS, duration_s=10.0)
        assert s.recall == pytest.approx(1.0)
        assert s.false_starts == 0 and s.mid_sentence_ends == 0
        assert s.end_delay_p50 == pytest.approx(0.6)

    def test_mid_sentence_split_and_noise(self):
        segs = [Segment(0.9, 1.5, 2.0), Segment(2.3, 2.9, 3.4), Segment(8.0, 8.5, 9.0)]
        s = harness.score(segs, self.WORDS, duration_s=10.0)
        assert s.mid_sentence_ends == 1  # answered after "1.4" though the sentence went on
        assert s.false_starts == 1  # 8.0-8.5 has no words
        assert s.recall < 1.0  # missed the last word

    def test_no_words_gives_full_recall_and_counts_noise(self):
        s = harness.score([Segment(1.0, 2.0, 2.5)], [], duration_s=60.0)
        assert s.recall == 1.0 and s.false_starts == 1
        assert s.false_starts_per_min == pytest.approx(1.0)


class TestChooseThreshold:
    def _s(self, recall, false_starts, mid=0):
        return harness.Score(recall, false_starts, mid, None, 1, 1.0)

    def test_picks_fewest_mistakes_above_recall_target(self):
        results = {0.3: self._s(0.99, 9), 0.5: self._s(0.97, 2), 0.7: self._s(0.80, 0)}
        assert harness.choose_threshold(results) == 0.5

    def test_ties_go_to_highest_threshold_with_near_best_recall(self):
        results = {0.3: self._s(1.0, 0), 0.5: self._s(0.995, 0), 0.7: self._s(0.96, 0)}
        assert harness.choose_threshold(results) == 0.5

    def test_falls_back_to_best_recall(self):
        results = {0.3: self._s(0.90, 9), 0.5: self._s(0.85, 2)}
        assert harness.choose_threshold(results) == 0.3


class TestEnvFile:
    def test_updates_existing_and_appends_new(self, tmp_path):
        env = tmp_path / ".env"
        env.write_text("# mine\nMAYA_VAD_THRESHOLD=0.4\nOTHER=1\n", encoding="utf-8")
        harness.update_env_file(env, {"MAYA_VAD_THRESHOLD": "0.55", "MAYA_VAD_SILENCE_MS": "700"}, "tuned")
        assert env.read_text(encoding="utf-8").splitlines() == [
            "# mine", "MAYA_VAD_THRESHOLD=0.55", "OTHER=1", "# tuned", "MAYA_VAD_SILENCE_MS=700",
        ]

    def test_creates_missing_file(self, tmp_path):
        env = tmp_path / ".env"
        harness.update_env_file(env, {"A": "1"}, "tuned")
        assert env.read_text(encoding="utf-8") == "# tuned\nA=1\n"


class TestLoadWav:
    def test_round_trip(self, tmp_path):
        path = tmp_path / "x.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(np.array([0, 16384, -32767], dtype="<i2").tobytes())
        audio = harness.load_wav(path)
        assert audio.dtype == np.float32
        assert audio.tolist() == pytest.approx([0.0, 0.5, -1.0], abs=1e-4)

    def test_rejects_wrong_rate(self, tmp_path):
        path = tmp_path / "x.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(48000)
            w.writeframes(b"\x00\x00")
        with pytest.raises(ValueError):
            harness.load_wav(path)
