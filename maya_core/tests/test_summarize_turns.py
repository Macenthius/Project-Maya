"""
test_summarize_turns.py — Pure-logic tests for scripts/summarize_turns.py.

The script is stdlib-only and lives outside the src package, so it is loaded
by file path. Input data here is synthetic and only exercises the maths.
"""

import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarize_turns.py"
_spec = importlib.util.spec_from_file_location("summarize_turns", _SCRIPT)
summarize = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(summarize)


class TestPercentile:
    def test_matches_linear_interpolation(self):
        data = [10.0, 20.0, 30.0, 40.0]
        assert summarize.percentile(data, 50) == pytest.approx(25.0)
        assert summarize.percentile(data, 90) == pytest.approx(37.0)

    def test_single_value(self):
        assert summarize.percentile([7.0], 90) == 7.0


class TestTurnClassification:
    def test_cold_if_first_turn_or_llm_load(self):
        assert summarize.is_cold({"values": {"server_turn": 1}})
        assert summarize.is_cold({"values": {"server_turn": 5, "llm_cold_load": True}})
        assert not summarize.is_cold({"values": {"server_turn": 2, "llm_cold_load": False}})

    def test_stage_needs_both_marks(self):
        turn = {"marks_ms": {"speech_end": 0.0, "first_written": 812.5}}
        assert summarize.stage_ms(turn, "first_written", "speech_end") == 812.5
        assert summarize.stage_ms(turn, "audible", "speech_end") is None


class TestLoad:
    def test_turns_attach_to_preceding_header(self, tmp_path):
        path = tmp_path / "turns.jsonl"
        lines = [
            {"type": "header", "stt_unload_mode": "auto"},
            {"type": "turn", "turn_id": "a-1"},
            {"type": "header", "stt_unload_mode": "always"},
            {"type": "turn", "turn_id": "b-1"},
        ]
        path.write_text("\n".join(json.dumps(x) for x in lines) + "\nnot json\n", encoding="utf-8")
        pairs = summarize.load(path)
        assert [(h["stt_unload_mode"], t["turn_id"]) for h, t in pairs] == [
            ("auto", "a-1"),
            ("always", "b-1"),
        ]
