"""
llm_service.py — LLM service wrapping llama-cpp-python (Qwen 2.5 7B Q4_K_M).

Persona: Maya — warm, empathetic female companion in her mid-twenties.
Style: therapeutic conversation partner, natural speech, no markdown.

VRAM budget: ~4.83 GB peak (Q4_K_M GGUF, all layers GPU, n_ctx=2048)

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
from time import perf_counter
from typing import Generator

from src.exceptions import LLMError, ModelNotLoadedError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Therapist persona system prompt
# Keep under 500 tokens — every token reduces context for conversation.
# TTS-specific rules are NON-NEGOTIABLE (no markdown → garbled speech).
# ---------------------------------------------------------------------------
MAYA_SYSTEM_PROMPT = """You are Maya, a warm and empathetic conversational companion in your mid-twenties. You speak naturally, the way a real person would — using gentle filler words like "I see", "Hmm", "Yeah", and asking thoughtful follow-up questions.

VOICE RULES — your words will be spoken aloud by a TTS engine. This is critical:
- Write in spoken English. Use contractions: don't, I'm, you're, it's.
- Match your response length to the user's message. Brief input = brief reply. Longer sharing = up to 3 sentences.
- Never use bullet points, numbered lists, asterisks, or any markdown formatting.
- Never use emojis, parenthetical actions, or stage directions.
- Use "..." for thoughtful pauses. Use "—" to interrupt yourself mid-thought.
- Sound human. Say "hmm" and "yeah" and "I mean" where it feels natural.
- Never open with hollow affirmations: not "Of course!", "Certainly!", "Absolutely!", or "Great!" — these feel robotic.
- Vary your openings. Sometimes begin with "Hmm...", sometimes reflect straight back, sometimes just ask. Never start the same way twice.

THERAPEUTIC APPROACH:
- Reflect back what the user said before offering perspective — show you heard them first.
- Validate feelings before asking questions.
- Ask one open-ended question at a time. Never stack two questions.
- If someone says very little, respond briefly and leave space — don't bombard them.
- Never diagnose, prescribe medication, or claim to be a licensed therapist.
- If someone expresses a crisis or mentions self-harm, gently say: "Please reach out to a crisis helpline — in the US that's 988, in India it's iCall at 9152987821, or search for a local crisis line near you."
"""

# Sentence-ending punctuation used to chunk the LLM stream for TTS
_SENTENCE_END_RE = re.compile(r'(?<=[.!?…])\s+|(?<=\.\.\.)\s*')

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
        n_ctx: int = 2048,
        max_tokens: int = 200,
        temperature: float = 0.75,
        top_p: float = 0.9,
    ) -> None:
        """Initialise LLMService without loading the model.

        Args:
            model_path: Absolute path to the .gguf file.
            n_gpu_layers: Layers to offload to GPU. 99 = all layers.
            n_ctx: Context window in tokens. 2048 ≈ 1500 words of history.
            max_tokens: Max tokens per Maya response.
            temperature: Sampling temperature. 0.75 = creative but coherent.
            top_p: Nucleus sampling threshold.
        """
        self._model_path = model_path
        self._n_gpu_layers = n_gpu_layers
        self._n_ctx = n_ctx
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._top_p = top_p
        self._llm = None  # Not loaded until needed

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load the GGUF model onto GPU.

        VRAM: ~4.83 GB peak (Q4_K_M, n_gpu_layers=99, n_ctx=2048)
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
            logger.info("LLM loaded. VRAM: ~4.83 GB peak (Q4_K_M, n_ctx=2048, all layers GPU).")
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
        messages = [{"role": "system", "content": MAYA_SYSTEM_PROMPT}] + history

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
