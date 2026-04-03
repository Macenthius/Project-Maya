"""
config.py — Centralised configuration for Maya Core.

All tuneable values live here. Precedence:
    Environment variable → .env file → defaults below.

Never hardcode paths, ports, or model names in service files.
"""

import os
from typing import Optional

from pydantic import BaseModel


class AudioConfig(BaseModel):
    """Audio I/O configuration.

    Sample rate notes:
      Browser mic input: 16,000 Hz (set in getUserMedia + AudioContext)
      Kokoro TTS output: 24,000 Hz (model native)
      Rust resampler: converts 24,000 → device rate (usually 48,000 Hz)
      cpal output stream: device_rate Hz (queried at runtime from hardware)
    """

    # VAD + STT input rate — must match browser AudioContext rate
    input_sample_rate: int = 16_000

    # Kokoro TTS native output rate — Rust engine resamples this to device rate
    tts_sample_rate: int = 24_000

    channels: int = 1
    # Mic chunk size: 512 samples @ 16kHz = 32ms per chunk
    chunk_size: int = 512


class STTConfig(BaseModel):
    """faster-whisper Speech-to-Text configuration.

    VRAM: ~500 MB (small model, INT8 quantisation)
    """

    model_size: str = os.environ.get("MAYA_STT_MODEL", "small")
    # int8_float16 = fast GPU inference with minimal VRAM
    compute_type: str = "int8_float16"
    device: str = os.environ.get("MAYA_STT_DEVICE", "cuda")
    # beam_size=1 maximises speed; accuracy loss is negligible for conversation
    beam_size: int = 1
    language: str = "en"


class LLMConfig(BaseModel):
    """Qwen 2.5 7B (Q4_K_M GGUF) configuration via llama-cpp-python.

    VRAM: ~4.5 GB (all layers GPU, n_ctx=4096)
    Assumes STT model has been unloaded first (sequential GPU protocol).
    """

    # Path to the downloaded .gguf file
    model_path: str = os.environ.get(
        "MAYA_LLM_MODEL_PATH",
        r"d:\Main\Project Polymath\Python\Maya\models\qwen2.5-7b-instruct-q4_k_m.gguf",
    )
    # GPU layers: 99 = offload everything; capped by available VRAM
    n_gpu_layers: int = int(os.environ.get("MAYA_LLM_GPU_LAYERS", "99"))
    # Context window: 4096 tokens ≈ ~3000 words of conversation history
    n_ctx: int = int(os.environ.get("MAYA_LLM_CTX", "4096"))
    # Max tokens per Maya response — keep responses concise
    max_tokens: int = int(os.environ.get("MAYA_LLM_MAX_TOKENS", "200"))
    temperature: float = float(os.environ.get("MAYA_LLM_TEMP", "0.75"))
    top_p: float = 0.9
    # Number of turns to retain in conversation history (user+assistant pairs)
    max_history_turns: int = 10


class TTSConfig(BaseModel):
    """Kokoro-82M ONNX TTS configuration.

    VRAM: 0 — runs entirely on CPU via ONNX Runtime.
    Models must be downloaded and placed at the paths below.
    Download from: https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0
    """

    model_path: str = os.environ.get(
        "MAYA_TTS_MODEL_PATH",
        r"d:\Main\Project Polymath\Python\Maya\models\kokoro-v1.0.onnx",
    )
    voices_path: str = os.environ.get(
        "MAYA_TTS_VOICES_PATH",
        r"d:\Main\Project Polymath\Python\Maya\models\voices-v1.0.bin",
    )
    # af_bella = warm, pleasant American female — best for therapeutic tone
    voice: str = os.environ.get("MAYA_TTS_VOICE", "af_bella")
    # Speed 1.0 = natural pace; slightly below can feel more thoughtful
    speed: float = float(os.environ.get("MAYA_TTS_SPEED", "0.95"))
    lang: str = "en-us"


class AppConfig(BaseModel):
    """Top-level application configuration."""

    audio: AudioConfig = AudioConfig()
    stt: STTConfig = STTConfig()
    llm: LLMConfig = LLMConfig()
    tts: TTSConfig = TTSConfig()
    websocket_port: int = int(os.environ.get("MAYA_PORT", "8000"))
    host: str = os.environ.get("MAYA_HOST", "0.0.0.0")
    # Log level: DEBUG for development, INFO for production
    log_level: str = os.environ.get("MAYA_LOG_LEVEL", "INFO")


# Singleton settings object — import this everywhere
settings = AppConfig()
