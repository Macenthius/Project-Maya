
import logging
import os
import sys
import tempfile
import numpy as np
import soundfile as sf
import torch

logger = logging.getLogger(__name__)

# Add the mini-omni2 repo directory to the path so we can import its modules.
try:
    from maya_core.src.config import settings
    OMNI_REPO_PATH = settings.model.checkpoint_dir
except ImportError:
    try:
        from src.config import settings
        OMNI_REPO_PATH = settings.model.checkpoint_dir
    except ImportError:
        OMNI_REPO_PATH = r"d:\Main\Project Polymath\Python\Maya\checkpoint\mini-omni2"

OMNI_REPO_PATH = os.path.abspath(OMNI_REPO_PATH)
if os.path.exists(OMNI_REPO_PATH) and OMNI_REPO_PATH not in sys.path:
    sys.path.insert(0, OMNI_REPO_PATH)


class InferenceEngine:
    """
    Wraps the official OmniInference class from the mini-omni2 repository.

    Architecture (from the mini-omni2 repo):
      - Whisper (small) : encodes audio input into features
      - litgpt GPT      : custom transformer that reasons over the features
      - SNAC 24kHz codec: decodes audio token streams back to waveform

    The generator function `run_AT_batch_stream(audio_path)` yields
    (audio_bytes, text_chunk) pairs in real-time.
    """

    def __init__(self, checkpoint_dir: str = None, device: str = "cuda:0"):
        # Resolve checkpoint directory
        if checkpoint_dir is None:
            checkpoint_dir = os.path.join(
                os.path.dirname(__file__), "..", "..", "..", "checkpoint", "mini-omni2"
            )
        self.checkpoint_dir = os.path.abspath(checkpoint_dir)
        self.device = device
        self._engine = None

        if not os.path.exists(self.checkpoint_dir):
            logger.warning(
                "Checkpoint not found at %s. Run `python scripts/download_model.py`.",
                self.checkpoint_dir
            )
            return

        self._load_engine()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_engine(self):
        """Import OmniInference and initialise it."""
        try:
            from inference import OmniInference  # type: ignore  (mini-omni2 repo)
            logger.info("Loading Mini-Omni2 from %s ...", self.checkpoint_dir)
            self._engine = OmniInference(
                ckpt_dir=self.checkpoint_dir,
                device=self.device
            )
            warmup_sample = os.path.join(self.checkpoint_dir, "data", "samples", "output1.wav")
            if os.path.exists(warmup_sample):
                logger.info("Warming up inference engine...")
                self._engine.warm_up(sample=warmup_sample)
            logger.info("Mini-Omni2 ready.")
        except ImportError:
            logger.exception(
                "Cannot import OmniInference. Ensure %s exists and "
                "`pip install -r checkpoint/mini-omni2/requirements.txt` has been run.",
                OMNI_REPO_PATH
            )
        except Exception:
            logger.exception("Failed to load InferenceEngine")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def ready(self) -> bool:
        return self._engine is not None

    def generate_audio(self, audio_chunk: np.ndarray, sample_rate: int = 24000) -> np.ndarray:
        """
        High-level helper: write audio to a temp WAV file, run inference,
        collect all streamed audio bytes, and return a float32 numpy array.

        Args:
            audio_chunk : float32 numpy array of recorded speech.
            sample_rate : sample rate of ``audio_chunk`` (AudioService = 24 kHz).

        Returns:
            float32 numpy array at 24 kHz, or empty array on failure.
        """
        if not self.ready:
            logger.warning("generate_audio called but engine is not initialised.")
            return np.array([], dtype=np.float32)

        if audio_chunk.size == 0:
            return np.array([], dtype=np.float32)

        try:
            # Mini-Omni2 needs a WAV file on disk (whisper.load_audio / pad_or_trim)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name

            # Write the captured audio.  Mini-Omni2 resamples to 16 kHz internally
            # via `whisper.load_audio`, so any sample rate is fine here.
            sf.write(tmp_path, audio_chunk, sample_rate)

            logger.info("Running Audio->Audio inference...")
            raw_bytes_list: list[bytes] = []
            for audio_bytes, text_chunk in self._engine.run_AT_batch_stream(tmp_path):
                if text_chunk:
                    logger.debug("Transcript chunk: %s", text_chunk)
                if audio_bytes:
                    raw_bytes_list.append(audio_bytes)

            # Combine all audio byte chunks and convert to float32
            if not raw_bytes_list:
                return np.array([], dtype=np.float32)

            combined = b"".join(raw_bytes_list)
            # SNAC outputs int16 bytes at 24 kHz
            audio_int16 = np.frombuffer(combined, dtype=np.int16)
            audio_float32 = audio_int16.astype(np.float32) / 32768.0
            return audio_float32

        except Exception:
            logger.exception("generate_audio error")
            return np.array([], dtype=np.float32)
        finally:
            # Clean up the temp file
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass

    def generate_audio_stream(self, audio_chunk: np.ndarray, sample_rate: int = 24000):
        """
        Generator version: yields float32 audio chunks as they stream from the model.
        Use this in the WebSocket loop for lower latency.

        Yields:
            np.ndarray : float32 sub-chunk (approx. 4 SNAC frames at a time).
        """
        if not self.ready or audio_chunk.size == 0:
            return

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
            sf.write(tmp_path, audio_chunk, sample_rate)

            for audio_bytes, text_chunk in self._engine.run_AT_batch_stream(tmp_path):
                if text_chunk:
                    logger.debug("Transcript chunk: %s", text_chunk)
                if audio_bytes:
                    chunk_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
                    yield chunk_int16.astype(np.float32) / 32768.0
        except Exception:
            logger.exception("generate_audio_stream error")
        finally:
            try:
                if tmp_path and os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass
