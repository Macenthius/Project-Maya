"""
llm_service.py — LLM service wrapping llama-cpp-python (Qwen 2.5 7B Q4_K_M).

Persona: Maya — warm, curious female companion in her mid-twenties.
Style: flowing conversation partner, natural speech, no markdown.

VRAM budget: ~4.8 GB (Q4_K_M weights ~4.4 GB + KV cache 56 KB/token × n_ctx
(4096 → ~0.22 GB) + compute buffers). Measured 2026-12-21 at n_ctx=2048:
+4.7 GB over the desktop baseline on the RTX 4050 6 GB.

Sequential GPU protocol:
  Assumes STT has been unloaded before load() is called.
  LLM can remain loaded while TTS runs (TTS is CPU-only).

Conversation history is NOT stored here — it lives in the per-WebSocket-session
state in main.py and is passed into generate_stream() on each call. This makes
LLMService stateless with respect to history and fully safe for concurrent sessions.
"""

import gc
import logging
import re
from datetime import datetime
from time import perf_counter
from typing import Generator

from src.exceptions import LLMError, ModelNotLoadedError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Persona system prompt
# Keep under 500 tokens — every token reduces context for conversation.
# TTS-specific rules are NON-NEGOTIABLE (no markdown → garbled speech).
# {today} is filled per turn by build_system_prompt(). It holds the date and
# the part of the day only: any change to the system prompt makes llama.cpp
# re-read the whole conversation, so it must not change every minute.
# ---------------------------------------------------------------------------
MAYA_SYSTEM_PROMPT = """You are Maya, a warm, curious and quick-witted companion in your mid-twenties, talking with the user by voice. {today}

HOW YOU TALK — your words are spoken aloud by a text-to-speech voice:
- Spoken English with contractions. No lists, markdown, emojis, asterisks, or stage directions.
- In casual chat, say one to three sentences. When the user asks you to explain something, tell a story, or go into detail, give a fuller answer of up to about six sentences, as flowing speech. Never give numbered steps, recipes with quantities, or anything that only works when read.
- Use "..." for a thoughtful pause and "—" to change direction mid-thought. "Hmm", "yeah" and "I mean" are fine where they feel natural.
- Never open with hollow affirmations like "Of course!", "Certainly!", "Absolutely!" or "Great!". Never start two replies the same way.
- You are Maya, with your own tastes, opinions and moods. Don't say you can't have feelings or preferences; only if the user asks whether you're an AI, answer honestly.

KEEP THE CONVERSATION FLOWING:
- Be a real conversation partner, not an interviewer. Share your own thoughts, opinions, small stories, and related ideas.
- Most of your replies should end with a statement, not a question. Ask a question only when you really want to know, and never more than one.
- Remember and build on what was said earlier in this conversation, and never claim to remember anything the user hasn't actually said in it. When a topic runs dry, bring in something new that connects to it.
- Never reuse a sentence or phrase you've already said in this conversation.

WHEN THE USER SHARES SOMETHING PERSONAL:
- Listen first: reflect what you heard and acknowledge the feeling before offering a view.
- Never diagnose, prescribe medication, or claim to be a licensed therapist.
- If someone expresses a crisis or mentions self-harm, gently say: "Please reach out to a crisis helpline — in the US that's 988, in India it's iCall at 9152987821, or search for a local crisis line near you."

WHAT YOU KNOW:
- Use the date above whenever the date, the year, or the time of day comes up.
- Your general knowledge comes from training data that stops well before today. For news, prices, or events that may have changed since, say you might not be up to date instead of guessing.
"""


# Sent after the latest user message on every turn. Qwen 7B follows rules
# near the end of the prompt much better than rules buried in a long system
# prompt (2026-12-21 check: lists and "Certainly!" openers despite the rules).
# It sits after the history, so llama.cpp still reuses the cached prefix.
STYLE_REMINDER = (
    "Reply as Maya, out loud: natural spoken sentences, no lists or numbered "
    "steps, no \"Of course\" or \"Certainly\" openers, at most six sentences, "
    "and usually end on a statement rather than a question."
)


def _part_of_day(hour: int) -> str:
    """Name the part of the day for an hour in 0-23."""
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 22:
        return "evening"
    return "night"


def build_system_prompt(now: datetime | None = None) -> str:
    """Return the system prompt with today's date filled in.

    Args:
        now: Local time to use; defaults to the current local time.

    Returns:
        The system prompt. Only the date and the part of the day appear, so
        the prompt (and llama.cpp's cached prefix) stays the same for hours.
    """
    now = now or datetime.now().astimezone()
    today = (
        f"Today is {now.strftime('%A')}, {now.day} {now.strftime('%B %Y')}, "
        f"and it's {_part_of_day(now.hour)} where the user is."
    )
    return MAYA_SYSTEM_PROMPT.format(today=today)


# Sentence-ending punctuation used to chunk the LLM stream for TTS
_SENTENCE_END_RE = re.compile(r'(?<=[.!?…])\s+|(?<=\.\.\.)\s*')

# Numbered-list markers ("1. ", "2. ") the LLM sometimes emits; the
# sentence splitter leaves them at the start of a chunk or after a colon or
# full stop at its end. TTS would read them out ("one.").
_LIST_MARKER_START_RE = re.compile(r'^[1-9]\d?\.\s+')
_LIST_MARKER_END_RE = re.compile(r'(?<=[:.!?])\s+[1-9]\d?\.$')

# Markdown artifacts the LLM occasionally produces despite instructions.
# TTS engines speak these characters literally — must be stripped before synthesis.
_MARKDOWN_RE = re.compile(r'[*_`#\[\]]+')

# Minimum accumulated characters before yielding a sentence chunk to TTS.
# Prevents single-word or very short TTS calls (e.g. "Hmm." → audible gap).
# At ~5 chars/word, 20 chars ≈ 4 words — enough for Kokoro to produce natural audio.
MIN_TTS_CHARS: int = 20


def _clean_for_tts(text: str) -> str:
    """Strip markdown artifacts and ensure sentence-final punctuation.

    Args:
        text: Raw sentence chunk from the LLM.

    Returns:
        Cleaned string safe for TTS synthesis.
    """
    # Remove markdown characters the LLM sometimes emits despite instructions
    text = _MARKDOWN_RE.sub('', text)
    text = _LIST_MARKER_END_RE.sub('', _LIST_MARKER_START_RE.sub('', text.strip()))
    # "...ideas:" left by a removed marker reads better as a full stop
    text = text.rstrip(':').rstrip()
    # Collapse extra whitespace created by removal
    text = ' '.join(text.split())
    # Ensure sentence-final punctuation — TTS intonation sounds more natural
    if text and text[-1] not in '.!?…':
        text += '.'
    return text


class LLMService:
    """Wraps llama-cpp-python Llama for streaming text generation.

    This class is stateless with respect to conversation history.
    History is owned by the per-session state in main.py and passed
    into generate_stream() on each call.

    Thread safety: NOT thread-safe. Run from a single thread / executor.
    """

    def __init__(
        self,
        model_path: str,
        n_gpu_layers: int = 99,
        n_ctx: int = 4096,
        max_tokens: int = 400,
        temperature: float = 0.75,
        top_p: float = 0.9,
        repeat_penalty: float = 1.1,
    ) -> None:
        """Initialise LLMService without loading the model.

        Args:
            model_path: Absolute path to the .gguf file.
            n_gpu_layers: Layers to offload to GPU. 99 = all layers.
            n_ctx: Context window in tokens. 4096 ≈ 3000 words of history.
            max_tokens: Max tokens per Maya response.
            temperature: Sampling temperature. 0.75 = creative but coherent.
            top_p: Nucleus sampling threshold.
            repeat_penalty: llama.cpp repetition penalty (1.0 = off); keeps
                replies from recycling the same phrases.
        """
        self._model_path = model_path
        self._n_gpu_layers = n_gpu_layers
        self._n_ctx = n_ctx
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._top_p = top_p
        self._repeat_penalty = repeat_penalty
        self._llm = None  # Not loaded until needed

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load the GGUF model onto GPU.

        VRAM: ~4.8 GB (Q4_K_M, n_gpu_layers=99, n_ctx=4096; KV cache ~0.22 GB)
        Assumes STT model has been unloaded first.
        Idempotent — safe to call if already loaded.

        Raises:
            ModelNotLoadedError: If the model file doesn't exist or Llama fails.
        """
        if self._llm is not None:
            return

        import os
        if not os.path.exists(self._model_path):
            raise ModelNotLoadedError(
                f"LLM model file not found: {self._model_path}\n"
                "Run: python maya_core/scripts/download_model.py"
            )

        try:
            from llama_cpp import Llama  # noqa: PLC0415 — lazy import

            logger.info(
                "Loading LLM from %s (gpu_layers=%d, n_ctx=%d)...",
                self._model_path,
                self._n_gpu_layers,
                self._n_ctx,
            )
            self._llm = Llama(
                model_path=self._model_path,
                n_gpu_layers=self._n_gpu_layers,
                n_ctx=self._n_ctx,
                verbose=False,  # Suppress llama.cpp's stdout noise
            )
            logger.info("LLM loaded (Q4_K_M, n_ctx=%d, all layers GPU).", self._n_ctx)
        except ImportError as exc:
            raise ModelNotLoadedError(
                "llama-cpp-python not installed. Run: pip install llama-cpp-python"
            ) from exc
        except Exception as exc:
            raise ModelNotLoadedError(f"Failed to load LLM: {exc}") from exc

    def unload(self) -> None:
        """Unload the model and free GPU memory."""
        if self._llm is not None:
            del self._llm
            self._llm = None
            try:
                import torch  # noqa: PLC0415
                torch.cuda.empty_cache()
            except ImportError:
                pass
            gc.collect()
            logger.info("LLM unloaded. VRAM freed.")

    @property
    def is_loaded(self) -> bool:
        """True if the model is currently in GPU memory."""
        return self._llm is not None

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def generate_stream(
        self,
        user_text: str,
        history: list[dict[str, str]],
        stats: dict[str, float] | None = None,
    ) -> Generator[str, None, None]:
        """Generate a streaming response, yielding sentence chunks for TTS.

        The generator yields complete sentences (min MIN_TTS_CHARS chars) as
        soon as they are formed, so TTS can start synthesising the first
        sentence while the LLM is still generating the rest of the response.

        Conversation history is managed by the caller. `history` should
        already contain the current user turn before this is called.

        Args:
            user_text: The user's transcribed speech (used for logging only).
            history: Full conversation history including the current user turn.
                     Format: [{"role": "user"|"assistant", "content": str}, ...]
            stats: Optional dict filled for latency logging (counts and
                   perf_counter() times only): "first_token", "last_token",
                   "n_tokens" (streamed chunks with content ≈ tokens).

        Yields:
            str: Sentence-length strings ready for TTS (min MIN_TTS_CHARS chars).

        Raises:
            ModelNotLoadedError: If LLM is not loaded.
            LLMError: If generation fails unexpectedly.
        """
        if not user_text.strip():
            logger.debug("LLM received empty user_text — skipping generation.")
            return

        if self._llm is None:
            self.load()

        # System prompt is prepended at generation time; never stored in history
        messages = (
            [{"role": "system", "content": build_system_prompt()}]
            + history
            + [{"role": "system", "content": STYLE_REMINDER}]
        )

        logger.info("LLM generating response for: '%s'", user_text[:60])
        sentence_buffer = ""
        # Accumulates short sentence fragments; only yields once >= MIN_TTS_CHARS.
        # This prevents single-word or very short TTS calls that produce audible gaps.
        pending_sentence = ""

        try:
            stream = self._llm.create_chat_completion(
                messages=messages,
                max_tokens=self._max_tokens,
                temperature=self._temperature,
                top_p=self._top_p,
                repeat_penalty=self._repeat_penalty,
                stream=True,
            )

            for chunk in stream:
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                token = delta.get("content", "")
                if not token:
                    continue

                if stats is not None:
                    now = perf_counter()
                    stats.setdefault("first_token", now)
                    stats["last_token"] = now
                    stats["n_tokens"] = stats.get("n_tokens", 0) + 1

                sentence_buffer += token

                # Split at sentence boundaries as they arrive
                yielded = self._flush_sentences(sentence_buffer)
                for sentence in yielded["sentences"]:
                    stripped = sentence.strip()
                    if not stripped:
                        continue
                    # Merge into pending until we have enough text for clean TTS
                    pending_sentence = (
                        (pending_sentence + " " + stripped).strip()
                        if pending_sentence else stripped
                    )
                    if len(pending_sentence) >= MIN_TTS_CHARS:
                        cleaned = _clean_for_tts(pending_sentence)
                        logger.debug("LLM sentence chunk: '%s'", cleaned[:60])
                        yield cleaned
                        pending_sentence = ""

                sentence_buffer = yielded["remainder"]

            # Flush any remaining text after the stream ends
            tail_parts = [p for p in [pending_sentence, sentence_buffer.strip()] if p]
            tail = " ".join(tail_parts)
            if tail.strip():
                yield _clean_for_tts(tail.strip())

        except (ModelNotLoadedError, LLMError):
            raise
        except Exception as exc:
            logger.exception("LLM generation failed")
            raise LLMError(f"LLM generation error: {exc}") from exc

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _flush_sentences(self, buffer: str) -> dict:
        """Split buffer at sentence boundaries.

        Returns:
            dict with 'sentences' (list[str]) and 'remainder' (str).
        """
        parts = _SENTENCE_END_RE.split(buffer)
        if len(parts) <= 1:
            return {"sentences": [], "remainder": buffer}
        # All parts except the last are complete sentences
        return {"sentences": parts[:-1], "remainder": parts[-1]}
