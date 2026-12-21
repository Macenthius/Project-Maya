"""
test_utterance_merge.py — A pause mid-message must not split it in two.

Drives the real WebSocket handler with mocked services: the user speaks,
pauses (VAD "end"), and resumes before Maya has said anything. The two
segments must become one turn: one user message, one reply, one history entry.
"""

import json
import threading
import time
from pathlib import Path

import numpy as np

from src.timing import TurnLog
from tests.conftest import pcm_bytes

FIRST_STT_DELAY_S = 0.4  # keeps turn 1 busy while the user resumes talking


def _read_records(path: Path, n: int, timeout_s: float = 3.0) -> list[dict]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.exists():
            lines = path.read_text(encoding="utf-8").splitlines()
            if len(lines) >= n:
                return [json.loads(line) for line in lines]
        time.sleep(0.02)
    raise AssertionError(f"timing log did not reach {n} line(s)")


class TestUtteranceMerge:
    def test_resuming_before_reply_merges_into_one_turn(
        self, test_app, mock_stt_service, mock_llm_service, monkeypatch, tmp_path
    ):
        import src.main as main_module  # noqa: PLC0415 — imported after mocks

        client, mock_vad = test_app
        log_path = tmp_path / "turns.jsonl"
        monkeypatch.setattr(main_module, "turn_log", TurnLog(log_path))

        calls: list[int] = []
        first_call_started = threading.Event()

        def _transcribe(audio: np.ndarray, _sr: int) -> str:
            calls.append(audio.size)
            if len(calls) == 1:
                first_call_started.set()
                time.sleep(FIRST_STT_DELAY_S)  # user resumes during this
                return "first half"
            return "first half and second half"

        mock_stt_service.transcribe.side_effect = _transcribe
        # A fresh iterator per call (return_value would share one iterator).
        mock_llm_service.generate_stream.side_effect = lambda *a, **k: iter(
            ["Okay, I hear you.", "Tell me more."]
        )

        chunk = pcm_bytes(np.full(512, 0.1, dtype=np.float32))
        segment = [{"start": 0.0}, None, None, None, {"end": 0.2}]  # 4 chunks each
        mock_vad.process_chunk.side_effect = segment + segment

        frames: list[dict] = []
        with client.websocket_connect("/ws") as ws:
            ws.receive_json()  # initial status
            for _ in range(5):
                ws.send_bytes(chunk)
            assert first_call_started.wait(2.0)
            for _ in range(5):  # resume talking while turn 1 is transcribing
                ws.send_bytes(chunk)
            for _ in range(80):
                msg = ws.receive_json()
                if msg["type"] != "viz":
                    frames.append(msg)
                if msg["type"] == "transcript" and msg["role"] == "maya":
                    break

        users = [f for f in frames if f["type"] == "transcript" and f["role"] == "user"]
        mayas = [f for f in frames if f["type"] == "transcript" and f["role"] == "maya"]
        assert [u["merge"] for u in users] == [False, True]
        assert users[-1]["text"] == "first half and second half"
        assert len(mayas) == 1
        assert not [f for f in frames if f["type"] == "error"]

        # The second STT call got both segments' audio (8 chunks of 512).
        assert calls == [4 * 512, 8 * 512]

        # Only the merged text reached the LLM history, once.
        history = mock_llm_service.generate_stream.call_args_list[-1].args[1]
        user_entries = [h["content"] for h in history if h["role"] == "user"]
        assert user_entries == ["first half and second half"]

        rec1, rec2 = sorted(
            (r for r in _read_records(log_path, 2) if r["type"] == "turn"),
            key=lambda r: r["turn_index"],
        )
        assert rec1["values"]["status"] == "merged"
        assert rec1["values"]["merged_into_next"] is True
        assert rec2["values"]["status"] == "ok"
        assert rec2["values"]["merged_segments"] == 2
        assert rec2["values"]["utterance_chunks"] == 8


class TestCanMerge:
    def _ctx(self, chunks: int = 4, **values):
        import src.main as main_module  # noqa: PLC0415
        from src.timing import TurnTimer  # noqa: PLC0415

        timer = TurnTimer("s", 1)
        for key, value in values.items():
            timer.set(key, value)
        return main_module._TurnContext(timer=timer, audio=[np.zeros(512)] * chunks)

    def test_no_previous_turn(self):
        import src.main as main_module  # noqa: PLC0415
        assert main_module._can_merge(None, 4) is False

    def test_running_or_interrupted_silent_turn_merges(self):
        import src.main as main_module  # noqa: PLC0415
        for status in (None, "interrupted", "cancelled"):
            ctx = self._ctx(status=status) if status else self._ctx()
            assert main_module._can_merge(ctx, 4) is True

    def test_turn_that_already_spoke_does_not_merge(self):
        import src.main as main_module  # noqa: PLC0415
        ctx = self._ctx()
        ctx.timer.mark("first_enqueued")
        assert main_module._can_merge(ctx, 4) is False

    def test_finished_turn_does_not_merge(self):
        import src.main as main_module  # noqa: PLC0415
        for status in ("ok", "empty_transcript", "discarded_short", "stt_failed"):
            assert main_module._can_merge(self._ctx(status=status), 4) is False

    def test_merged_length_is_capped(self):
        import src.main as main_module  # noqa: PLC0415
        cap = main_module.MAX_MERGED_SPEECH_CHUNKS
        assert main_module._can_merge(self._ctx(chunks=cap), 1) is False

    def test_remove_history_entry_by_identity(self):
        import src.main as main_module  # noqa: PLC0415
        a = {"role": "user", "content": "same"}
        b = {"role": "user", "content": "same"}
        history = [a, b]
        main_module._remove_history_entry(history, b)
        assert history == [a] and history[0] is a
        main_module._remove_history_entry(history, None)  # no-op
        assert history == [a]
