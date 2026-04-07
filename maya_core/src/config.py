"""
config.py — Centralised configuration for Maya Core.

All tuneable values live here. Precedence:
    Environment variable → .env file → defaults below.

Never hardcode paths, ports, or model names in service files.
"""

import os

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


class VADConfig(BaseModel):
    """Silero VAD configuration.

    threshold: Speech probability threshold in [0, 1].
      0.5 = default, good for quiet home environments.
      0.6–0.7 = noisier spaces (office, open-plan).
      0.3–0.4 = soft-spoken users or distant microphone.
    min_speech_duration_ms: Utterances shorter than this are discarded.
      300ms filters coughs, clicks, and speaker bleed-through.
    """

    threshold: float = float(os.environ.get("MAYA_VAD_THRESHOLD", "0.5"))
    min_speech_duration_ms: int = int(os.environ.get("MAYA_VAD_MIN_MS", "300"))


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

    VRAM: ~4.83 GB peak (weights ~4.3 GB + KV cache ~0.18 GB + CUDA ~0.35 GB,
          n_ctx=2048). Leaves ~1.17 GB headroom on the RTX 4050 6 GB.
    STT is guaranteed unloaded before LLM inference (see main.py VRAM protocol).
    """

    # Path to the downloaded .gguf file
    model_path: str = os.environ.get(
        "MAYA_LLM_MODEL_PATH",
        r"d:\Main\Project Polymath\Python\Maya\models\qwen2.5-7b-instruct-q4_k_m.gguf",
    )
    # GPU layers: 99 = offload everything; capped by available VRAM
    n_gpu_layers: int = int(os.environ.get("MAYA_LLM_GPU_LAYERS", "99"))
    # Context window: 2048 tokens — reduced from 4096 to keep VRAM safe.
    # Math: Q4_K_M weights (~4.3 GB) + KV cache at 2048 (~0.18 GB) +
    #       CUDA overhead (~0.35 GB) = ~4.83 GB — leaves ~1.17 GB headroom
    #       on the RTX 4050 6 GB, enough for STT coexistence during load.
    n_ctx: int = int(os.environ.get("MAYA_LLM_CTX", "2048"))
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
    # Voices the user can select at runtime via the UI voice selector.
    # All are valid Kokoro-onnx v1.0 presets loaded from the single voices-v1.0.bin file.
    available_voices: list[str] = [
        v.strip()
        for v in os.environ.get(
            "MAYA_TTS_AVAILABLE_VOICES",
            "af_bella,af_sarah,am_adam,bf_emma",
        ).split(",")
        if v.strip()
    ]


class AppConfig(BaseModel):
    """Top-level application configuration."""

    audio: AudioConfig = AudioConfig()
    vad: VADConfig = VADConfig()
    stt: STTConfig = STTConfig()
    llm: LLMConfig = LLMConfig()
    tts: TTSConfig = TTSConfig()
    websocket_port: int = int(os.environ.get("MAYA_PORT", "8000"))
    host: str = os.environ.get("MAYA_HOST", "0.0.0.0")
    # Log level: DEBUG for development, INFO for production
    log_level: str = os.environ.get("MAYA_LOG_LEVEL", "INFO")

    # CORS — comma-separated list of allowed origins.
    # Override via MAYA_ALLOWED_ORIGINS env var for staging/production deployments.
    # Default: Vite dev server ports on localhost only.
    allowed_origins: list[str] = [
        o.strip()
        for o in os.environ.get(
            "MAYA_ALLOWED_ORIGINS",
            "http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173",
        ).split(",")
        if o.strip()
    ]


# Singleton settings object — import this everywhere
settings = AppConfig()
