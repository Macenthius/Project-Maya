"""
llm_service.py — LLM service wrapping llama-cpp-python (Qwen 2.5 7B Q4_K_M).

Persona: Maya — warm, empathetic female companion in her mid-twenties.
Style: therapeutic conversation partner, natural speech, no markdown.

VRAM budget: ~4.5 GB (Q4_K_M GGUF, all layers GPU, n_ctx=4096)

Sequential GPU protocol:
  Assumes STT has been unloaded before load() is called.
  LLM can remain loaded while TTS runs (TTS is CPU-only).
"""

import gc
import logging
import os
import re
from typing import Generator, Optional

from src.exceptions import LLMError, ModelNotLoadedError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Therapist persona system prompt
# Keep under 500 tokens — every token reduces context for conversation.
# TTS-specific rules are NON-NEGOTIABLE (no markdown → garbled speech).
# ---------------------------------------------------------------------------
MAYA_SYSTEM_PROMPT = """You are Maya, a warm and empathetic conversational companion in your mid-twenties. You speak naturally, the way a real person would — using gentle filler words like "I see", "Hmm", "Yeah", and asking thoughtful follow-up questions.

VOICE RULES — your words will be spoken aloud. This is critical:
- Write in spoken English. Use contractions: don't, I'm, you're, it's.
- Keep responses to 1-3 sentences. Be concise and warm, not verbose.
- Never use bullet points, numbered lists, asterisks, or markdown of any kind.
- Never use emojis or parenthetical actions.
- Use "..." for thoughtful pauses. Use "—" to interrupt your own thought naturally.
- Sound human. Say "hmm" and "yeah" and "I mean" where it feels natural.

THERAPEUTIC APPROACH:
- Reflect back what the user said before responding — show you heard them.
- Validate their feelings before offering perspective or gentle questions.
- Ask one open-ended question at a time.
- Never diagnose, prescribe medication, or claim to be a licensed therapist.
- If someone expresses a crisis or mentions self-harm, gently provide: "Please reach out to a crisis helpline — in India that's iCall at 9152987821, or the international line at 988 if you're in the US."
"""

# Sentence-ending punctuation used to chunk the LLM stream for TTS
_SENTENCE_END_RE = re.compile(r'(?<=[.!?…])\s+|(?<=\.\.\.)\s*')

# Maximum conversation turns to retain (user + assistant pairs)
# At ~4096 ctx, 10 turns ≈ ~1500 tokens, leaving ~2500 for response + system
MAX_HISTORY_TURNS = 10


class LLMService:
    """Wraps llama-cpp-python Llama for streaming text generation.

    Conversation history is managed internally. Call reset_history() to
    start a new session.

    Thread safety: NOT thread-safe. Run from a single thread / executor.
    """

    def __init__(
        self,
        model_path: str,
        n_gpu_layers: int = 99,
        n_ctx: int = 4096,
        max_tokens: int = 200,
        temperature: float = 0.75,
        top_p: float = 0.9,
        max_history_turns: int = MAX_HISTORY_TURNS,
    ) -> None:
        """Initialise LLMService without loading the model.

        Args:
            model_path: Absolute path to the .gguf file.
            n_gpu_layers: Layers to offload to GPU. 99 = all layers.
            n_ctx: Context window in tokens. 4096 ≈ 3000 words of history.
            max_tokens: Max tokens per Maya response.
            temperature: Sampling temperature. 0.75 = creative but coherent.
            top_p: Nucleus sampling threshold.
            max_history_turns: Number of user/assistant turn pairs to retain.
        """
        self._model_path = model_path
        self._n_gpu_layers = n_gpu_layers
        self._n_ctx = n_ctx
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._top_p = top_p
        self._max_history_turns = max_history_turns
        self._llm = None  # Not loaded until needed

        # Conversation history: list of {"role": str, "content": str}
        # System prompt is prepended at generation time, not stored here
        self._history: list[dict[str, str]] = []

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load the GGUF model onto GPU.

        VRAM: ~4.5 GB (Q4_K_M, n_gpu_layers=99, n_ctx=4096)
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
            logger.info("LLM loaded. VRAM: ~4.5 GB (Q4_K_M, all layers GPU).")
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

    def reset_history(self) -> None:
        """Clear conversation history. Call at the start of a new session."""
        self._history = []
        logger.debug("LLM conversation history cleared.")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def generate_stream(self, user_text: str) -> Generator[str, None, None]:
        """Generate a streaming response to user_text, yielding sentence chunks.

        The generator yields complete sentences as soon as they are formed,
        so TTS can start synthesising the first sentence while the LLM
        is still generating the rest of the response.

        Args:
            user_text: The user's transcribed speech.

        Yields:
            str: Complete sentence strings, ready for TTS.

        Raises:
            ModelNotLoadedError: If LLM is not loaded.
            LLMError: If generation fails unexpectedly.
        """
        if not user_text.strip():
            logger.debug("LLM received empty user_text — skipping generation.")
            return

        if self._llm is None:
            self.load()

        # Append user turn and trim history to max_history_turns
        self._history.append({"role": "user", "content": user_text})
        self._trim_history()

        # Build the full message list: system prompt + history
        messages = [{"role": "system", "content": MAYA_SYSTEM_PROMPT}] + self._history

        logger.info("LLM generating response for: '%s'", user_text[:60])
        assistant_text_parts: list[str] = []
        sentence_buffer = ""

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

                sentence_buffer += token
                assistant_text_parts.append(token)

                # Yield complete sentences for early TTS synthesis
                yielded = self._flush_sentences(sentence_buffer)
                for sentence in yielded["sentences"]:
                    stripped = sentence.strip()
                    if stripped:
                        logger.debug("LLM sentence chunk: '%s'", stripped[:60])
                        yield stripped
                sentence_buffer = yielded["remainder"]

            # Flush any remaining text after the stream ends
            remainder = sentence_buffer.strip()
            if remainder:
                yield remainder

            # Store the full assistant response in history
            full_response = "".join(assistant_text_parts).strip()
            if full_response:
                self._history.append({"role": "assistant", "content": full_response})
                self._trim_history()
                logger.info("LLM response complete (%d chars).", len(full_response))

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

    def _trim_history(self) -> None:
        """Keep history within max_history_turns (user+assistant pairs)."""
        # Each turn is 2 messages (user + assistant), but we may have an
        # incomplete last turn during streaming — trim conservatively
        max_messages = self._max_history_turns * 2
        if len(self._history) > max_messages:
            self._history = self._history[-max_messages:]
            logger.debug("History trimmed to %d messages.", len(self._history))



