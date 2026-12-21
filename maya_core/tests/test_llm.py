"""
test_llm.py — Unit tests for LLMService.

All tests run WITHOUT GPU or llama-cpp-python installed.
llama_cpp.Llama is fully mocked at module-import time.

Conversation history is now owned by the caller (main.py per-session state),
not by LLMService. These tests verify that generate_stream() uses the history
it receives and yields well-formed sentence chunks.
"""

import sys
import types
from unittest.mock import MagicMock

import pytest


# ---------------------------------------------------------------------------
# Mock llama_cpp BEFORE importing llm_service
# ---------------------------------------------------------------------------
def _build_mock_llama_cpp():
    mock_llama_cpp = types.ModuleType("llama_cpp")

    # Simulate streaming token chunks
    def _mock_completion(**kwargs):
        sentences = [
            {"choices": [{"delta": {"content": "Hmm, "}}]},
            {"choices": [{"delta": {"content": "I hear you. "}}]},
            {"choices": [{"delta": {"content": "That sounds really tough."}}]},
            # End of stream
            {"choices": [{"delta": {}}]},
        ]
        yield from sentences

    mock_llm_instance = MagicMock()
    mock_llm_instance.create_chat_completion = MagicMock(side_effect=_mock_completion)

    mock_llama_cpp.Llama = MagicMock(return_value=mock_llm_instance)
    return mock_llama_cpp, mock_llm_instance


_mock_llama_cpp, _mock_llm = _build_mock_llama_cpp()
# Force-override: conftest.py injects a generic llama_cpp mock first (module-level).
# setdefault() would silently keep that generic mock, causing generate_stream to
# iterate over a plain MagicMock (which yields nothing). Override to ensure the
# test-specific mock with the crafted _mock_completion side_effect is used.
sys.modules["llama_cpp"] = _mock_llama_cpp

from src.services.llm_service import LLMService, MIN_TTS_CHARS  # noqa: E402
from src.exceptions import LLMError, ModelNotLoadedError  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def llm(tmp_path):
    """Fresh LLMService with a dummy model path."""
    dummy_gguf = tmp_path / "qwen.gguf"
    dummy_gguf.write_bytes(b"GGUF")
    return LLMService(
        model_path=str(dummy_gguf),
        n_gpu_layers=0,  # CPU-only for tests
        n_ctx=2048,
        max_tokens=100,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestLLMServiceLifecycle:
    def test_starts_unloaded(self, llm):
        assert not llm.is_loaded

    def test_load_marks_as_loaded(self, llm):
        llm.load()
        assert llm.is_loaded

    def test_unload_marks_as_not_loaded(self, llm):
        llm.load()
        llm.unload()
        assert not llm.is_loaded

    def test_load_is_idempotent(self, llm):
        llm.load()
        model_before = llm._llm
        llm.load()
        assert llm._llm is model_before

    def test_load_raises_if_file_missing(self, tmp_path):
        svc = LLMService(model_path=str(tmp_path / "nonexistent.gguf"))
        with pytest.raises(ModelNotLoadedError):
            svc.load()


class TestLLMServiceGenerate:
    def test_generate_stream_yields_sentences(self, llm):
        sentences = list(llm.generate_stream("I've been feeling anxious lately.", []))
        assert len(sentences) >= 1
        assert all(isinstance(s, str) for s in sentences)
        assert all(len(s) > 0 for s in sentences)

    def test_generate_stream_skips_empty_input(self, llm):
        sentences = list(llm.generate_stream("   ", []))
        assert sentences == []

    def test_generate_stream_passes_history_to_llm(self, llm):
        """LLM call should include provided history messages."""
        history = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]
        list(llm.generate_stream("How are you?", history))
        call_kwargs = _mock_llm.create_chat_completion.call_args
        messages_sent = call_kwargs.kwargs.get("messages") or call_kwargs.args[0]
        # System prompt + 2 history turns + current user turn should all be present
        roles = [m["role"] for m in messages_sent]
        assert roles[0] == "system"
        assert "user" in roles
        assert "assistant" in roles

    def test_generate_stream_no_mutation_of_history(self, llm):
        """generate_stream must not modify the caller's history list."""
        history: list[dict] = []
        list(llm.generate_stream("Test input", history))
        # History remains unchanged — caller owns mutation
        assert history == []

    def test_generate_stream_yields_above_min_tts_chars(self, llm):
        """Every yielded chunk should meet or exceed MIN_TTS_CHARS."""
        sentences = list(llm.generate_stream("Tell me something.", []))
        # The final flush chunk may be shorter if it's the only remaining text
        if len(sentences) > 1:
            for s in sentences[:-1]:
                assert len(s) >= MIN_TTS_CHARS, (
                    f"Chunk '{s}' is shorter than MIN_TTS_CHARS={MIN_TTS_CHARS}"
                )


class TestLLMServiceSentenceChunking:
    def test_flush_sentences_splits_on_period(self, llm):
        result = llm._flush_sentences("Hello. How are you? ")
        assert len(result["sentences"]) >= 1

    def test_flush_sentences_keeps_incomplete_as_remainder(self, llm):
        result = llm._flush_sentences("This is incomplete")
        assert result["sentences"] == []
        assert result["remainder"] == "This is incomplete"

    def test_flush_sentences_handles_ellipsis(self, llm):
        result = llm._flush_sentences("Hmm... that makes sense. ")
        assert "sentences" in result


class TestLLMServiceStats:
    def test_stats_count_tokens_and_times(self, llm):
        """stats gets token count and first/last token times (no text)."""
        stats: dict = {}
        list(llm.generate_stream("Hello there.", [], stats=stats))
        # The mock stream has 3 chunks with content and 1 empty end chunk.
        assert stats["n_tokens"] == 3
        assert stats["last_token"] >= stats["first_token"]
        assert set(stats) == {"n_tokens", "first_token", "last_token"}

    def test_stats_is_optional(self, llm):
        assert len(list(llm.generate_stream("Hello there.", []))) >= 1


class TestSystemPrompt:
    def test_prompt_states_the_given_date_and_part_of_day(self):
        from datetime import datetime

        from src.services.llm_service import build_system_prompt

        prompt = build_system_prompt(datetime(2026, 12, 21, 20, 55))
        assert "Monday, 21 December 2026" in prompt
        assert "evening" in prompt
        assert "{today}" not in prompt

    def test_prompt_is_stable_within_a_part_of_day(self):
        """Same prompt all evening, so llama.cpp can reuse its cached prefix."""
        from datetime import datetime

        from src.services.llm_service import build_system_prompt

        assert build_system_prompt(datetime(2026, 12, 21, 18, 1)) == \
            build_system_prompt(datetime(2026, 12, 21, 21, 59))
        assert build_system_prompt(datetime(2026, 12, 21, 11, 0)) != \
            build_system_prompt(datetime(2026, 12, 21, 13, 0))

    def test_generate_stream_sends_dated_system_prompt(self, llm):
        list(llm.generate_stream("What year is it?", [{"role": "user", "content": "What year is it?"}]))
        messages = _mock_llm.create_chat_completion.call_args.kwargs["messages"]
        assert messages[0]["role"] == "system"
        assert "Today is" in messages[0]["content"]
        assert "{today}" not in messages[0]["content"]

    def test_generate_stream_applies_repeat_penalty(self, tmp_path):
        gguf = tmp_path / "q.gguf"
        gguf.write_bytes(b"GGUF")
        svc = LLMService(model_path=str(gguf), n_gpu_layers=0, repeat_penalty=1.15)
        list(svc.generate_stream("Hi", [{"role": "user", "content": "Hi"}]))
        assert _mock_llm.create_chat_completion.call_args.kwargs["repeat_penalty"] == 1.15

    def test_style_reminder_follows_the_latest_user_message(self, llm):
        from src.services.llm_service import STYLE_REMINDER

        history = [{"role": "user", "content": "Tell me a story."}]
        list(llm.generate_stream("Tell me a story.", history))
        messages = _mock_llm.create_chat_completion.call_args.kwargs["messages"]
        assert messages[-2] == history[-1]
        assert messages[-1] == {"role": "system", "content": STYLE_REMINDER}


class TestCleanForTTS:
    def test_strips_list_markers_but_keeps_numbers(self):
        from src.services.llm_service import _clean_for_tts

        assert _clean_for_tts("Here are a few ideas: 1.") == "Here are a few ideas."
        assert _clean_for_tts("2. Pasta with tomato sauce is easy.") == "Pasta with tomato sauce is easy."
        assert _clean_for_tts("I turned 25.") == "I turned 25."
        assert _clean_for_tts("It is 2026. Then what?") == "It is 2026. Then what?"
