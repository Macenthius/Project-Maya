"""
test_history_budget.py — Conversation history is trimmed by size, in batches.

History used to be cut to the last 10 exchanges. It is now kept until it no
longer fits the LLM context, then trimmed in one go (to LLM_HISTORY_TRIM_TO of
the budget) so the prompt's start changes rarely.
"""

from src.config import LLM_HISTORY_TRIM_TO, LLMConfig
from src.main import _trim_history


def _msgs(n: int, size: int = 100) -> list[dict[str, str]]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": "x" * size}
            for i in range(n)]


class TestTrimHistory:
    def test_history_within_budget_is_untouched(self):
        history = _msgs(40)  # 4,000 chars
        _trim_history(history, budget_chars=4000)
        assert len(history) == 40

    def test_over_budget_trims_to_fraction_in_one_go(self):
        history = _msgs(41)  # 4,100 chars > 4,000
        _trim_history(history, budget_chars=4000)
        total = sum(len(m["content"]) for m in history)
        assert total <= 4000 * LLM_HISTORY_TRIM_TO
        # Next turn fits again: no trimming on every turn.
        history.append({"role": "assistant", "content": "y" * 100})
        before = list(history)
        _trim_history(history, budget_chars=4000)
        assert history == before

    def test_trimmed_history_starts_with_user(self):
        history = _msgs(41)
        _trim_history(history, budget_chars=4000)
        assert history[0]["role"] == "user"

    def test_newest_message_is_always_kept(self):
        history = [{"role": "user", "content": "z" * 10_000}]
        _trim_history(history, budget_chars=100)
        assert len(history) == 1

    def test_keeps_the_most_recent_messages(self):
        history = _msgs(41)
        history[-1]["content"] = "latest"
        _trim_history(history, budget_chars=4000)
        assert history[-1]["content"] == "latest"


class TestHistoryBudget:
    def test_default_budget_holds_far_more_than_ten_exchanges(self):
        cfg = LLMConfig()
        # A typical exchange: ~100 chars said by the user + ~200 by Maya.
        assert cfg.history_budget_chars // 300 >= 25

    def test_budget_never_negative(self):
        cfg = LLMConfig(n_ctx=256, max_tokens=400)
        assert cfg.history_budget_chars == 0
