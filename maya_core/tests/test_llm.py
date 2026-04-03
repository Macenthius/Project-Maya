"""
test_llm.py — Unit tests for LLMService.

All tests run WITHOUT GPU or llama-cpp-python installed.
llama_cpp.Llama is fully mocked at module-import time.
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
sys.modules.setdefault("llama_cpp", _mock_llama_cpp)

from src.services.llm_service import LLMService  # noqa: E402
from src.exceptions import LLMError, ModelNotLoadedError  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def llm(tmp_path):
    """Fresh LLMService with a dummy model path."""
    # Create a dummy file so the existence check passes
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

    def test_reset_history_clears_history(self, llm):
        llm._history = [{"role": "user", "content": "test"}]
        llm.reset_history()
        assert llm._history == []


class TestLLMServiceGenerate:
    def test_generate_stream_yields_sentences(self, llm):
        sentences = list(llm.generate_stream("I've been feeling anxious lately."))
        assert len(sentences) >= 1
        assert all(isinstance(s, str) for s in sentences)
        assert all(len(s) > 0 for s in sentences)

    def test_generate_stream_appends_to_history(self, llm):
        list(llm.generate_stream("Hello"))
        # After generation, history should have user + assistant turns
        assert any(m["role"] == "user" for m in llm._history)
        assert any(m["role"] == "assistant" for m in llm._history)

    def test_generate_stream_skips_empty_input(self, llm):
        sentences = list(llm.generate_stream("   "))
        assert sentences == []

    def test_generate_stream_trims_history_at_max(self, llm):
        """History should not grow beyond max_history_turns * 2 messages."""
        llm._max_history_turns = 2
        for i in range(10):
            list(llm.generate_stream(f"Message {i}"))
        assert len(llm._history) <= 4  # 2 turns × 2 messages each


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
