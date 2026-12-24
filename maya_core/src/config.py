"""
config.py — Centralised configuration for Maya Core.

All tuneable values live here. Precedence:
    Environment variable → .env file → defaults below.

Never hardcode paths, ports, or model names in service files.
"""

import os
from pathlib import Path

from pydantic import BaseModel

# Repo root = three levels up from this file (maya_core/src/config.py).
REPO_ROOT: Path = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# .env support (middle layer of the precedence above)
# ---------------------------------------------------------------------------
def load_env_file(path: Path) -> dict[str, str]:
    """Load KEY=VALUE lines from `path` into os.environ, without overriding.

    Real environment variables win over the file (setdefault), so a one-off
    `MAYA_X=... python -m src.main` still works. Blank lines and # comments are
    skipped; values may be wrapped in single or double quotes. A missing file
    is fine. No dependency on python-dotenv: the format needed here is tiny.

    Args:
        path: The .env file to read.

    Returns:
        The key/value pairs found in the file (whether or not they were applied).
    """
    if not path.is_file():
        return {}
    found: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        found[key] = value
        os.environ.setdefault(key, value)
    return found


# MAYA_ENV_FILE picks another file; set it to "" to skip .env (the tests do).
_ENV_FILE = os.environ.get("MAYA_ENV_FILE", str(REPO_ROOT / ".env"))
if _ENV_FILE:
    load_env_file(Path(_ENV_FILE))

# ---------------------------------------------------------------------------
# Model file locations
# ---------------------------------------------------------------------------

# Default models folder is <repo>/models — the same folder that
# maya_core/scripts/download_model.py saves to. MAYA_MODELS_DIR overrides it
# (e.g. to keep the ~5 GB of weights on another drive).
MODELS_DIR: Path = Path(os.environ.get("MAYA_MODELS_DIR", str(REPO_ROOT / "models")))

LLM_MODEL_FILENAME = "qwen2.5-7b-instruct-q4_k_m.gguf"
TTS_MODEL_FILENAME = "kokoro-v1.0.onnx"
TTS_VOICES_FILENAME = "voices-v1.0.bin"
TURN_MODEL_FILENAME = "smart-turn-v3.2-cpu.onnx"

# Conversation-history budget (see LLMConfig.history_budget_chars).
LLM_SYSTEM_PROMPT_TOKENS = 600  # Maya's prompt is ~520 tokens; rounded up
LLM_CONTEXT_MARGIN_TOKENS = 100  # chat-template tokens per message, rounding
LLM_CHARS_PER_TOKEN = 3  # conservative; English text averages ~4
# When history exceeds the budget, trim it down to this fraction in one go.
# Trimming a little every turn would change the prompt's start every turn and
# make llama.cpp re-read the whole conversation each time.
LLM_HISTORY_TRIM_TO = 0.6

# Smart Turn end-of-turn detection, on by default.
_TURN_DETECTOR_ON: bool = os.environ.get("MAYA_TURN_DETECTOR", "1") != "0"
VAD_SILENCE_MS_WITH_TURN = 300  # silence before asking Smart Turn
VAD_SILENCE_MS_WITHOUT_TURN = 500  # silence that ends a turn on its own


def _model_path(env_var: str, filename: str) -> str:
    """Resolve one model file path.

    A per-file env var wins; otherwise the file is looked up in MODELS_DIR.

    Args:
        env_var: Name of the per-file override variable.
        filename: File name inside MODELS_DIR.

    Returns:
        Absolute path as a string (the services take str paths).
    """
    override = os.environ.get(env_var)
    if override:
        return str(Path(override))
    return str(MODELS_DIR / filename)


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

    # Seconds between checks of the system default output device. When it
    # changes (headphones plugged in, Bluetooth connected) the Rust engine
    # reopens its stream there. 0 disables the check (stay on the start device).
    device_poll_s: float = float(os.environ.get("MAYA_AUDIO_DEVICE_POLL_S", "1.0"))

    # Opt-in: save the mic audio each session sends (after the browser's echo
    # cancellation / noise suppression) to record_dir/<session>.wav, for VAD
    # calibration with scripts/vad_harness.py. Stores the user's voice — off
    # by default, local only (logs/ is git-ignored).
    record_input: bool = os.environ.get("MAYA_RECORD_INPUT", "0") == "1"
    record_dir: str = os.environ.get("MAYA_RECORD_DIR", str(REPO_ROOT / "logs" / "recordings"))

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

    threshold: float = float(os.environ.get("MAYA_VAD_THRESHOLD", "0.4"))
    min_speech_duration_ms: int = int(os.environ.get("MAYA_VAD_MIN_MS", "300"))
    # Silence that ends an utterance. Silero's default (100 ms) cut users off
    # at every breath. Longer = fewer split messages but later replies: every
    # turn waits this long after the user stops before the pipeline starts.
    # MAYA_VAD_SILENCE_MS wins when set; otherwise see silence_ms().
    min_silence_ms_override: int | None = (
        int(os.environ["MAYA_VAD_SILENCE_MS"]) if os.environ.get("MAYA_VAD_SILENCE_MS") else None
    )
    # Longest single utterance before a forced flush (memory guard). 60 s of
    # 16 kHz float32 = 3.84 MB. faster-whisper handles this length in one call.
    max_utterance_s: float = float(os.environ.get("MAYA_VAD_MAX_UTTERANCE_S", "60"))

    def silence_ms(self, turn_detector_active: bool) -> int:
        """VAD end-of-speech silence for a session, in ms.

        With Smart Turn active this silence only *asks* whether the turn is
        over (the model decides), so it is shorter: 300 ms + ~200 ms of
        inference ≈ the old 500 ms when the user is done. Without it (off, or
        model file missing) the silence alone ends the turn: 500 ms.
        """
        if self.min_silence_ms_override is not None:
            return self.min_silence_ms_override
        return VAD_SILENCE_MS_WITH_TURN if turn_detector_active else VAD_SILENCE_MS_WITHOUT_TURN


class STTConfig(BaseModel):
    """faster-whisper Speech-to-Text configuration.

    Device: CPU (int8). GPU path requires cublas64_12.dll from the CUDA 12 toolkit.
    Set MAYA_STT_DEVICE=cuda and MAYA_STT_COMPUTE_TYPE=int8_float16 to enable GPU STT.
    """

    model_size: str = os.environ.get("MAYA_STT_MODEL", "small")
    # int8 = CPU-compatible; int8_float16 requires cublas64_12.dll (CUDA toolkit)
    compute_type: str = os.environ.get("MAYA_STT_COMPUTE_TYPE", "int8")
    device: str = os.environ.get("MAYA_STT_DEVICE", "cpu")
    # beam_size=1 maximises speed; accuracy loss is negligible for conversation
    beam_size: int = 1
    language: str = "en"
    # Drop Whisper segments rated probably-not-speech above this (see
    # stt_service.DEFAULT_NO_SPEECH_MAX for the measurements behind 0.2).
    no_speech_max: float = float(os.environ.get("MAYA_STT_NO_SPEECH_MAX", "0.2"))
    # Unload STT after every transcription? auto = only when it may be on the
    # GPU (device != cpu), to keep VRAM free for the LLM. On CPU, unloading
    # just forces a model reload next turn. always/never force either way
    # (for A/B latency tests). See stt_unload_each_turn().
    unload_each_turn: str = os.environ.get("MAYA_STT_UNLOAD_EACH_TURN", "auto")


class LLMConfig(BaseModel):
    """Qwen 2.5 7B (Q4_K_M GGUF) configuration via llama-cpp-python.

    VRAM: measured 2026-12-21 at n_ctx=2048: 5,371 of 6,141 MB in use with the
    LLM loaded (desktop baseline ~660 MB), ~770 MB free. KV cache for Qwen2.5-7B
    is 2 (K,V) × 28 layers × 4 KV heads × 128 dims × 2 bytes = 56 KB/token, so
    n_ctx=4096 adds ~112 MB over 2048 (~0.22 GB KV) and leaves ~0.6 GB free.
    8192 would add ~336 MB plus larger compute buffers: too tight on 6 GB.
    STT runs on the CPU by default (0 VRAM).
    """

    # Path to the downloaded .gguf file (override: MAYA_LLM_MODEL_PATH)
    model_path: str = _model_path("MAYA_LLM_MODEL_PATH", LLM_MODEL_FILENAME)
    # GPU layers: 99 = offload everything; capped by available VRAM
    n_gpu_layers: int = int(os.environ.get("MAYA_LLM_GPU_LAYERS", "99"))
    # Context window (tokens): system prompt + conversation history + reply.
    n_ctx: int = int(os.environ.get("MAYA_LLM_CTX", "4096"))
    # Longest reply in tokens (~300 words). The prompt keeps casual replies
    # short; this only stops long answers from being cut off mid-sentence.
    max_tokens: int = int(os.environ.get("MAYA_LLM_MAX_TOKENS", "400"))
    temperature: float = float(os.environ.get("MAYA_LLM_TEMP", "0.75"))
    top_p: float = 0.9
    # Discourages recycled phrases (llama.cpp; 1.0 = off).
    repeat_penalty: float = float(os.environ.get("MAYA_LLM_REPEAT_PENALTY", "1.1"))

    @property
    def history_budget_chars(self) -> int:
        """Characters of conversation history that safely fit in n_ctx.

        n_ctx minus the reply, the system prompt and a margin, at a
        conservative LLM_CHARS_PER_TOKEN (English averages ~4 chars/token).
        """
        tokens = self.n_ctx - self.max_tokens - LLM_SYSTEM_PROMPT_TOKENS - LLM_CONTEXT_MARGIN_TOKENS
        return max(0, tokens) * LLM_CHARS_PER_TOKEN


class TTSConfig(BaseModel):
    """Kokoro-82M ONNX TTS configuration.

    VRAM: 0 — runs entirely on CPU via ONNX Runtime.
    Models must be downloaded and placed at the paths below.
    Download from: https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0
    """

    # Overrides: MAYA_TTS_MODEL_PATH, MAYA_TTS_VOICES_PATH
    model_path: str = _model_path("MAYA_TTS_MODEL_PATH", TTS_MODEL_FILENAME)
    voices_path: str = _model_path("MAYA_TTS_VOICES_PATH", TTS_VOICES_FILENAME)
    # af_bella = warm, pleasant American female — Maya's fixed voice
    voice: str = "af_bella"
    # Speed 1.0 = natural pace; slightly below can feel more thoughtful
    speed: float = float(os.environ.get("MAYA_TTS_SPEED", "0.95"))
    lang: str = "en-us"


class TurnConfig(BaseModel):
    """Smart Turn v3 end-of-turn detection (see src/services/turn_service.py).

    VRAM: 0 — ~9 MB ONNX model on CPU, ~0.2 s per check.
    After VAD silence, the model judges whether the user finished or is only
    pausing. If pausing, Maya waits until the user speaks again (same
    utterance) or the total silence reaches max_pause_ms.
    """

    enabled: bool = _TURN_DETECTOR_ON
    model_path: str = _model_path("MAYA_TURN_MODEL_PATH", TURN_MODEL_FILENAME)
    # Probability at or above which the turn counts as complete (upstream default 0.5).
    threshold: float = float(os.environ.get("MAYA_TURN_THRESHOLD", "0.5"))
    # Longest silence after the last word before Maya answers anyway, in ms
    # (includes the VAD silence). Bounds the wait when the model is wrong.
    max_pause_ms: int = int(os.environ.get("MAYA_TURN_MAX_PAUSE_MS", "2000"))
    # ONNX Runtime intra-op threads; 0 = runtime default (all cores).
    threads: int = int(os.environ.get("MAYA_TURN_THREADS", "0"))


class TimingConfig(BaseModel):
    """Per-turn latency logging (see src/timing.py and docs/MEASURING.md).

    One JSON line per turn is appended to log_path. Records contain only IDs,
    timestamps, lengths and counts — never transcript text.
    """

    # MAYA_TIMING=0 turns the log file off (marks are still taken; they are cheap).
    enabled: bool = os.environ.get("MAYA_TIMING", "1") != "0"
    log_path: str = os.environ.get("MAYA_TIMING_LOG", str(REPO_ROOT / "logs" / "turns.jsonl"))
    # NVML device index used for VRAM readings (pynvml is optional).
    gpu_index: int = int(os.environ.get("MAYA_GPU_INDEX", "0"))
    # Seconds to wait after a turn ends before reading the Rust "audible"
    # timestamp: a one-sentence reply can finish before its first sample has
    # left the speaker. Only applies when the Rust engine is in use.
    settle_s: float = float(os.environ.get("MAYA_TIMING_SETTLE_S", "1.0"))


class EchoConfig(BaseModel):
    """Keeping Maya from hearing herself on speakers (src/services/echo_service.py).

    CPU only, 0 VRAM. WebRTC AEC3 needs the optional `livekit` package; without
    it echo cancellation is off and the other two guards still apply.
    """

    # Echo cancellation on the mic stream (off: MAYA_ECHO_CANCEL=0)
    enabled: bool = os.environ.get("MAYA_ECHO_CANCEL", "1") != "0"
    # While Maya is speaking, speech must last this long before it stops her.
    # Short sounds (echo leaking through, coughs, "mm-hm") are ignored.
    barge_in_min_ms: int = int(os.environ.get("MAYA_BARGE_IN_MIN_MS", "400"))
    # Before stopping her, transcribe that sound and stop only for real words
    # that are not her own. Session bb042d25 (2026-12-21, laptop speakers):
    # echo got past the canceller and cut off 10 of 19 replies; every one
    # transcribed as nothing or as her own words. Costs ~1.5-2 s of extra
    # barge-in time (Whisper on CPU). Off: MAYA_BARGE_IN_VERIFY=0.
    verify_barge_in: bool = os.environ.get("MAYA_BARGE_IN_VERIFY", "1") != "0"
    # A transcript heard while Maya spoke is dropped as her own echo when at
    # least this fraction of its words are, in order, words she just said.
    text_match: float = float(os.environ.get("MAYA_ECHO_TEXT_MATCH", "0.6"))
    # How far back "words she just said" reaches.
    text_window_s: float = 30.0


class AppConfig(BaseModel):
    """Top-level application configuration."""

    audio: AudioConfig = AudioConfig()
    vad: VADConfig = VADConfig()
    stt: STTConfig = STTConfig()
    llm: LLMConfig = LLMConfig()
    tts: TTSConfig = TTSConfig()
    turn: TurnConfig = TurnConfig()
    echo: EchoConfig = EchoConfig()
    timing: TimingConfig = TimingConfig()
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


def missing_model_files(cfg: AppConfig = settings) -> dict[str, str]:
    """Return the model files that do not exist on disk.

    Only files that must be downloaded by hand are checked. faster-whisper and
    Silero VAD download themselves on first use, so they are not listed.

    Args:
        cfg: Settings to check. Defaults to the global settings.

    Returns:
        Mapping of model name → the exact path that was looked up.
        Empty if every file is present.
    """
    expected = {
        "llm": cfg.llm.model_path,
        "tts_model": cfg.tts.model_path,
        "tts_voices": cfg.tts.voices_path,
    }
    return {name: path for name, path in expected.items() if not Path(path).is_file()}


# Accepted spellings for MAYA_STT_UNLOAD_EACH_TURN.
_STT_UNLOAD_ALWAYS = {"always", "1", "true", "yes", "on"}
_STT_UNLOAD_NEVER = {"never", "0", "false", "no", "off"}


def stt_unload_each_turn(mode: str, device: str) -> bool:
    """Decide whether STT is unloaded after every transcription.

    Args:
        mode: "auto", "always" or "never" (also 1/0, true/false). Unknown
            values are treated as "auto".
        device: faster-whisper device ("cpu", "cuda", "auto", ...).

    Returns:
        True to unload each turn. In auto mode: True unless device is "cpu",
        because only a GPU-resident STT competes with the LLM for VRAM.
    """
    m = mode.strip().lower()
    if m in _STT_UNLOAD_ALWAYS:
        return True
    if m in _STT_UNLOAD_NEVER:
        return False
    return device.strip().lower() != "cpu"
