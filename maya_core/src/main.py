"""
main.py — Maya Core FastAPI application.

Pipeline Architecture (STT + LLM + TTS, replacing Mini-Omni2):
  Browser mic (16kHz PCM) → WebSocket binary frames
    → VAD (Silero)                   — detects speech start/end
    → STT (faster-whisper, GPU)      — audio → text transcript
    → LLM (Qwen 2.5 7B, GPU)        — text → streaming response sentences
    → TTS (Kokoro-82M, CPU)          — each sentence → 24kHz audio
    → Rust AudioEngine (rubato)      — resample 24kHz → device rate → speaker

WebSocket Protocol:
  RECV binary: Float32Array PCM chunk (512 samples @ 16kHz) from browser mic
  RECV text:   JSON control messages {"type": "control", "action": "..."}
  SEND text:   JSON frames:
               {"type": "viz",        "vol": float}      — volume for UI animation
               {"type": "status",     "msg": str}        — status text update
               {"type": "transcript", "role": str,       — user/maya text
                                      "text": str}
               {"type": "error",      "msg": str}        — non-fatal error notice

VRAM Protocol (sequential GPU loading on RTX 4050, 6GB):
  STT runs on CPU by default (no VRAM) and stays loaded between turns.
  If MAYA_STT_DEVICE=cuda (~500 MB): on speech_end, unload STT → load LLM
  (~4.83 GB peak); STT lazy-reloads on the next speech end.
  LLM streams → TTS runs on CPU (~0 VRAM). LLM stays loaded after a response.

Interrupt Protocol:
  If the user speaks while Maya is responding, an interrupt_event is set.
  _stream_and_play checks this flag between sentences and exits early.
  The interrupted speech is queued as a new _handle_speech_end task, which
  awaits the inference_lock. When the interrupted pipeline releases the lock,
  the new task runs immediately. Only the most recent interrupting utterance
  is processed — stale intermediate tasks are cancelled.
"""

import asyncio
import json
import logging
import os
import platform
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from src.config import (
    LLM_HISTORY_TRIM_TO,
    MODELS_DIR,
    missing_model_files,
    settings,
    stt_unload_each_turn,
)
from src.exceptions import AudioPipelineError, LLMError, MayaError, ModelNotLoadedError
from src.model.vad import VADEngine
from src.services.audio_service import _RUST_AUDIO_AVAILABLE, AudioService
from src.services.echo_service import (
    EchoCanceller,
    PlaybackReference,
    SpokenLog,
    create_echo_canceller,
    echo_overlap,
    is_whisper_stock_phrase,
)
from src.services.llm_service import LLMService
from src.services.stt_service import STTService
from src.services.tts_service import TTSService
from src.services.turn_service import TurnDetector, create_turn_detector
from src.recording import SessionRecorder
from src.timing import AudibleProbe, TurnLog, TurnTimer, VramReader
from src.turn_gate import EndOfTurnGate, TurnCommit

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Thread pool — offloads blocking STT/LLM/TTS calls off the async event loop.
# max_workers=2: allows one active session + one queued.
# ---------------------------------------------------------------------------
_executor = ThreadPoolExecutor(max_workers=2)
# End-of-turn checks (~0.2 s, CPU) get their own thread so they never wait
# behind STT/LLM/TTS work, and the WS loop keeps receiving audio meanwhile.
_turn_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="turn")
# Barge-in checks: Whisper on a sound heard while Maya speaks, run beside the
# playing pipeline (which occupies _executor until the reply is generated).
_barge_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="barge")
# Longest audio a barge-in check transcribes (the latest part of the sound).
BARGE_CHECK_MAX_CHUNKS = 62  # 62 × 32 ms ≈ 2 s

# Serialises GPU access — prevents concurrent inference sessions from OOM-ing.
# STT and LLM both need the GPU; they must not run simultaneously.
inference_lock = asyncio.Lock()

# ---------------------------------------------------------------------------
# Global service instances — constructed once in lifespan, shared across sessions.
# ---------------------------------------------------------------------------
audio_service: AudioService
vad_engine_factory: type  # We construct a per-session VADEngine

stt_service: STTService
llm_service: LLMService
tts_service: TTSService
# Smart Turn end-of-turn model; None = off (VAD silence alone ends turns).
# Stays None in tests unless a test sets it.
turn_detector: TurnDetector | None = None
# Echo guards (src/services/echo_service.py). One speaker, so one reference and
# one log of Maya's speech for the whole server; written by the TTS worker via
# AudioService / _stream_and_play, read by every session. Thread-safe.
playback_reference = PlaybackReference()
spoken_log = SpokenLog(settings.echo.text_window_s)
# Makes each session's echo canceller; returns None when echo cancellation is
# off. Lifespan installs the real factory; tests keep this no-op or swap a mock.
echo_canceller_factory: Callable[[], EchoCanceller | None] = lambda: None

# Latency logging (src/timing.py). No-op defaults so tests and imports never
# touch NVML or the log file; lifespan swaps in the real ones.
vram_reader: VramReader = VramReader(enabled=False)
turn_log: TurnLog = TurnLog(None, enabled=False)
audible_probe = AudibleProbe()
# Delay before reading the Rust "audible" timestamp; 0 unless the Rust engine
# is in use (set in lifespan), so tests write their records immediately.
_timing_settle_s: float = 0.0
# STT lifecycle per turn (MAYA_STT_UNLOAD_EACH_TURN, default auto): unload
# after every transcription only when STT may be on the GPU. On CPU it stays
# loaded — unloading would only add a reload to every turn.
_stt_unload_each_turn: bool = stt_unload_each_turn(settings.stt.unload_each_turn, settings.stt.device)
# Turns that reached the pipeline since server start. Turn 1 is "cold".
_turns_started: int = 0

# ---------------------------------------------------------------------------
# Constants
# Anti-OOM guard: max_utterance_s (default 60 s) / 32 ms per chunk = 1875 chunks
# = 3.84 MB of float32 audio. Was 16 s, which cut long messages in two.
# Min duration guard: discard utterances shorter than ~300 ms to filter out
# coughs, clicks, and speaker echo bleed-through that VAD occasionally misfires on.
# Math: 300 ms / (512 samples / 16000 Hz) = 300 ms / 32 ms = ~10 chunks
# ---------------------------------------------------------------------------
_CHUNK_SAMPLES: int = 512  # browser AudioWorklet frame: 512 samples @ 16 kHz = 32 ms
MAX_SPEECH_BUFFER_CHUNKS: int = int(
    settings.vad.max_utterance_s * settings.audio.input_sample_rate / _CHUNK_SAMPLES
)
# Merged utterances (see _TurnContext) are capped at the same length.
MAX_MERGED_SPEECH_CHUNKS: int = MAX_SPEECH_BUFFER_CHUNKS
MIN_SPEECH_BUFFER_CHUNKS: int = 3    # ~96ms — below this, discard as noise (clicks/pops)
# End-of-turn gate is re-checked on this timer as well as on each mic chunk,
# so a decision never waits for the next chunk to arrive.
TURN_POLL_INTERVAL_S = 0.05
# A gap between mic chunks longer than this is logged and counted per turn
# (chunks are 32 ms apart when the browser streams normally).
MIC_GAP_LOG_S = 0.3
# The poll timer firing this much later than scheduled means the event loop
# was blocked; logged so a stall can be told apart from a browser gap.
LOOP_LAG_LOG_S = 0.25

# ---------------------------------------------------------------------------
# Security limits
# ---------------------------------------------------------------------------
# Expected mic chunk: 512 samples × 4 bytes = 2,048 bytes.
# 64 KB is 32× that — anything larger is not a valid audio frame.
MAX_BINARY_FRAME_BYTES: int = 65_536
# Control frames are tiny JSON objects; 4 KB is a generous cap.
MAX_TEXT_FRAME_BYTES: int = 4_096
# ~100 spoken words — hard cap on STT output before it reaches the LLM.
# Prevents runaway payloads if STT somehow produces very long strings.
MAX_USER_TEXT_CHARS: int = 500
# Reject connections beyond this count from a single IP.
MAX_CONNECTIONS_PER_IP: int = 3

# Common prompt-injection trigger phrases. Detection is informational — we log
# and continue rather than silently discard valid therapeutic conversations.
_INJECTION_PATTERNS: tuple[str, ...] = (
    "ignore all previous instructions",
    "ignore your instructions",
    "disregard the above",
    "you are now",
    "new instructions:",
    "system prompt",
)

# Per-IP WebSocket connection counter.
# Access is event-loop-safe: websocket_endpoint is an async function that runs
# exclusively on the event loop thread — no concurrent dict access is possible.
_active_connections: dict[str, int] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: initialise and teardown all services."""
    global audio_service, vad_engine_factory, stt_service, llm_service, tts_service
    global vram_reader, turn_log, _timing_settle_s, turn_detector, echo_canceller_factory

    logger.info("=" * 60)
    logger.info("Initialising Maya Core (STT + LLM + TTS pipeline)...")
    logger.info("=" * 60)

    # Say up front which hand-downloaded model files are missing, and where
    # we looked — otherwise the failure only shows up on the first turn.
    missing = missing_model_files()
    if missing:
        logger.warning("Models folder: %s", MODELS_DIR)
        for name, path in missing.items():
            logger.warning("Missing model file (%s): %s", name, path)
        logger.warning("Run: python maya_core/scripts/download_model.py")
    else:
        logger.info("All model files found under %s", MODELS_DIR)

    # Audio output
    audio_service = AudioService(device_poll_s=settings.audio.device_poll_s)
    audio_service.start()

    # VAD — model is loaded lazily inside VADEngine.__init__; instantiate per-session
    vad_engine_factory = VADEngine

    # Services — created here but models loaded lazily on first use
    stt_service = STTService(
        model_size=settings.stt.model_size,
        compute_type=settings.stt.compute_type,
        device=settings.stt.device,
        beam_size=settings.stt.beam_size,
        language=settings.stt.language,
        no_speech_max=settings.stt.no_speech_max,
    )

    # LLMService is now stateless w.r.t. conversation history.
    # History is managed per-session in websocket_endpoint.
    llm_service = LLMService(
        model_path=settings.llm.model_path,
        n_gpu_layers=settings.llm.n_gpu_layers,
        n_ctx=settings.llm.n_ctx,
        max_tokens=settings.llm.max_tokens,
        temperature=settings.llm.temperature,
        top_p=settings.llm.top_p,
        repeat_penalty=settings.llm.repeat_penalty,
    )

    tts_service = TTSService(
        model_path=settings.tts.model_path,
        voices_path=settings.tts.voices_path,
        voice=settings.tts.voice,
        speed=settings.tts.speed,
        lang=settings.tts.lang,
    )

    # Pre-load TTS (CPU-only, fast, ~300MB RAM) and STT at startup
    try:
        logger.info("Pre-loading TTS model (CPU, ~300MB RAM)...")
        tts_service.load()
        logger.info("TTS loaded.")
    except ModelNotLoadedError as exc:
        logger.error("TTS pre-load failed (non-fatal): %s", exc)

    try:
        logger.info(
            "Pre-loading STT model (device=%s, compute=%s)...",
            settings.stt.device,
            settings.stt.compute_type,
        )
        stt_service.load()
        logger.info("STT loaded.")
    except ModelNotLoadedError as exc:
        logger.error("STT pre-load failed (non-fatal): %s", exc)

    # End-of-turn detection (CPU, ~9 MB, 0 VRAM). Missing model or a load
    # failure turns it off; turns then end on VAD silence alone.
    turn_detector = create_turn_detector(
        settings.turn.enabled, settings.turn.model_path, settings.turn.threads
    )
    if turn_detector is not None:
        try:
            turn_detector.load()
            logger.info(
                "Smart Turn on: threshold %.2f, VAD silence %d ms, max pause %d ms.",
                settings.turn.threshold, settings.vad.silence_ms(True), settings.turn.max_pause_ms,
            )
        except Exception as exc:  # noqa: BLE001 — optional feature; never block startup
            logger.error("Smart Turn failed to load (%s) — end-of-turn detection off.", exc)
            turn_detector = None

    # Echo cancellation: probe once so a missing package is reported at startup.
    probe = create_echo_canceller(settings.echo.enabled, playback_reference)
    if probe is not None:
        probe.close()
        audio_service.playback_reference = playback_reference
        echo_canceller_factory = lambda: create_echo_canceller(True, playback_reference)  # noqa: E731
        logger.info("Echo cancellation on (WebRTC AEC3); barge-in needs %d ms of speech.",
                    settings.echo.barge_in_min_ms)
    else:
        logger.info("Echo cancellation off; barge-in needs %d ms of speech.",
                    settings.echo.barge_in_min_ms)

    logger.info(
        "STT unload mode: %s (MAYA_STT_UNLOAD_EACH_TURN=%s, device=%s).",
        "unload after every turn" if _stt_unload_each_turn else "keep loaded between turns",
        settings.stt.unload_each_turn,
        settings.stt.device,
    )

    # Latency logging: one header line per server start, then one line per turn.
    vram_reader = VramReader(gpu_index=settings.timing.gpu_index)
    turn_log = TurnLog(Path(settings.timing.log_path), enabled=settings.timing.enabled)
    if turn_log.enabled:
        logger.info("Per-turn timing log: %s", turn_log.path)
    turn_log.write_header(_timing_header())
    if settings.audio.record_input:
        logger.warning(
            "MAYA_RECORD_INPUT=1: saving microphone input of every session to %s",
            settings.audio.record_dir,
        )
    _timing_settle_s = settings.timing.settle_s if _RUST_AUDIO_AVAILABLE else 0.0

    logger.info("Maya Core ready. Listening on ws://%s:%d/ws", settings.host, settings.websocket_port)
    yield

    logger.info("Shutting down Maya Core...")
    audio_service.stop()
    stt_service.unload()
    llm_service.unload()
    tts_service.unload()
    if turn_detector is not None:
        turn_detector.unload()
    logger.info("Shutdown complete.")


def _timing_header() -> dict:
    """Describe this server run for the timing log (no user data, file names only).

    Written once per start so every turn can be tied to the exact devices,
    models and GPU it ran on.
    """
    return {
        "python": platform.python_version(),
        "os": platform.platform(),
        "stt_model": settings.stt.model_size,
        "stt_device": settings.stt.device,
        "stt_compute_type": settings.stt.compute_type,
        "stt_unload_setting": settings.stt.unload_each_turn,
        "stt_unload_mode": "unload_each_turn" if _stt_unload_each_turn else "keep_loaded",
        "llm_model_file": Path(settings.llm.model_path).name,
        "llm_n_gpu_layers": settings.llm.n_gpu_layers,
        "llm_n_ctx": settings.llm.n_ctx,
        "llm_max_tokens": settings.llm.max_tokens,
        "tts_model_file": Path(settings.tts.model_path).name,
        "tts_voice": settings.tts.voice,
        "rust_audio": _RUST_AUDIO_AVAILABLE,
        "device_sample_rate": audio_service.device_sample_rate,
        "audio_device": audio_service.device_name,
        "audio_device_poll_s": settings.audio.device_poll_s,
        "vad_threshold": settings.vad.threshold,
        "vad_silence_ms": settings.vad.silence_ms(turn_detector is not None),
        "turn_detector": turn_detector is not None,
        "turn_threshold": settings.turn.threshold,
        "turn_max_pause_ms": settings.turn.max_pause_ms,
        "echo_cancel": audio_service.playback_reference is not None,
        "barge_in_min_ms": settings.echo.barge_in_min_ms,
        "nvml": vram_reader.available,
        "vram_mb_at_start": vram_reader.used_mb(),
        **vram_reader.gpu_info(),
    }


app = FastAPI(title="Maya Core", version="2.0.0", lifespan=lifespan)

# CORS — origins come from config (MAYA_ALLOWED_ORIGINS env var or defaults).
# See config.py AppConfig.allowed_origins for defaults and override instructions.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# HTTP endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health_check() -> dict:
    """Readiness probe. Returns model loaded states and inference status.

    Frontend polls this before opening the WebSocket to confirm the backend
    is up and models are initialised.

    missing_models lists model names only. The full paths are in the startup
    log, not here, because /health is reachable by any client and should not
    expose the server's folder layout.
    """
    return {
        "status": "ok",
        "models": {
            "stt": stt_service.is_loaded,
            "llm": llm_service.is_loaded,
            "tts": tts_service.is_loaded,
        },
        "missing_models": sorted(missing_model_files()),
        "inference_busy": inference_lock.locked(),
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _send_json(ws: WebSocket, payload: dict) -> None:
    """Send a JSON control frame to the frontend. Swallows errors if WS is gone."""
    try:
        await ws.send_text(json.dumps(payload))
    except Exception:
        pass  # WS already closed; nothing further to do


def _trim_history(history: list[dict[str, str]], budget_chars: int) -> None:
    """Keep conversation history within the LLM context budget, in place.

    Nothing changes while the history fits. Once it is over budget, the oldest
    messages are dropped until it is under LLM_HISTORY_TRIM_TO of the budget,
    so the prompt's start (llama.cpp's reusable cached prefix) changes only
    once in a while instead of every turn. The newest message is always kept,
    and the history never starts with an assistant reply.

    Args:
        history: Mutable list of {"role": ..., "content": ...} dicts.
        budget_chars: Most characters of history that fit (see
            LLMConfig.history_budget_chars).
    """
    total = sum(len(m["content"]) for m in history)
    if total <= budget_chars or len(history) <= 1:
        return
    target = int(budget_chars * LLM_HISTORY_TRIM_TO)
    drop = 0
    while drop < len(history) - 1 and total > target:
        total -= len(history[drop]["content"])
        drop += 1
    while drop < len(history) - 1 and history[drop]["role"] != "user":
        drop += 1
    del history[:drop]
    logger.info("Session history trimmed: dropped %d oldest message(s), %d kept.",
                drop, len(history))


def _sanitize_user_text(text: str) -> str:
    """Apply basic prompt-injection guards to STT transcription.

    Truncates over-length input and logs suspicious injection patterns.
    The text content is truncated but injection phrases are NOT stripped —
    removal risks corrupting legitimate therapeutic content, and Qwen 2.5
    with a well-structured system prompt is robust against casual injection.

    Args:
        text: Raw transcription string from STT.

    Returns:
        Text truncated to MAX_USER_TEXT_CHARS if necessary, unchanged otherwise.
    """
    if len(text) > MAX_USER_TEXT_CHARS:
        logger.warning(
            "User text truncated: %d chars → %d (over-length guard).",
            len(text),
            MAX_USER_TEXT_CHARS,
        )
        text = text[:MAX_USER_TEXT_CHARS]

    lower = text.lower()
    for pattern in _INJECTION_PATTERNS:
        if pattern in lower:
            logger.warning(
                "Potential prompt injection in user text: pattern='%s'", pattern
            )
            break  # One log per utterance — no need to enumerate all matches

    return text


def _record_llm_stats(timer: TurnTimer, stats: dict[str, float]) -> None:
    """Copy LLM stream stats (token times and count) into the turn record.

    tokens/s uses the span from first to last token, so it measures
    generation speed only (first-token latency is reported separately).
    """
    n_tokens = int(stats.get("n_tokens", 0))
    timer.set("llm_tokens", n_tokens)
    first, last = stats.get("first_token"), stats.get("last_token")
    if first is not None:
        timer.mark_at("llm_first_token", first)
    if last is not None:
        timer.mark_at("llm_last_token", last)
    if first is not None and last is not None and n_tokens > 1 and last > first:
        timer.set("llm_tokens_per_s", round((n_tokens - 1) / (last - first), 1))


def _finish_turn_timing(timer: TurnTimer) -> None:
    """Write the turn's timing record once its queued audio writes are done.

    Queued on the audio thread so it runs after every write of this turn
    (FIFO); that guarantees the "first_written" mark is already set.
    If audio was sent, waits _timing_settle_s first so the Rust "audible"
    timestamp of a short reply has time to be recorded.
    """
    if timer.value("status") is None:
        timer.set("status", "unknown")

    def _write(engine: object) -> None:
        audible = audible_probe.read(engine, timer.value("audible_arm"))
        enqueued = timer.get("first_enqueued")
        # Sanity check: an onset before this turn's audio was queued is stale.
        if audible is not None and enqueued is not None and audible >= enqueued:
            timer.mark_at("audible", audible, once=True)
        # Output device that played this turn (speakers vs. headphones vs.
        # Bluetooth differ a lot in output latency). A device name, not user data.
        timer.set("audio_device", audio_service.device_name)
        timer.set("device_sample_rate", audio_service.device_sample_rate)
        start_switches = timer.value("device_switches_at_start")
        if start_switches is not None:
            timer.set("device_switched", audio_service.device_switches != start_switches)
        turn_log.write(timer.to_record())

    if _timing_settle_s > 0 and timer.has("first_enqueued"):
        loop = asyncio.get_running_loop()
        loop.call_later(_timing_settle_s, audio_service.run_on_audio_thread, _write)
    else:
        audio_service.run_on_audio_thread(_write)


@dataclass
class _TurnContext:
    """Links one turn to the WebSocket loop so it can be merged into the next.

    If the user starts talking again before Maya has said anything, the two
    utterances are one message split by a pause: the loop sets `superseded`,
    and the next turn transcribes both segments' audio together. The earlier
    turn then removes its user entry from the history (and sends nothing).
    Only touched on the event-loop thread.
    """

    timer: TurnTimer
    audio: list[np.ndarray]
    task: asyncio.Task | None = None
    user_entry: dict[str, str] | None = None
    superseded: bool = False


def _remove_history_entry(history: list[dict[str, str]], entry: dict[str, str] | None) -> None:
    """Remove exactly this entry object (by identity) if it is still in history."""
    if entry is None:
        return
    for i, item in enumerate(history):
        if item is entry:
            del history[i]
            return


def _can_merge(prev: _TurnContext | None, new_chunks: int) -> bool:
    """True if `prev` should be merged into the utterance that just ended.

    Merge only while Maya has not started speaking for `prev` (no audio
    queued) and `prev` is still running or was interrupted/cancelled by the
    new speech. Once she has spoken, new speech is a real reply/barge-in.
    """
    if prev is None or prev.timer.has("first_enqueued"):
        return False
    if prev.timer.value("status") not in (None, "interrupted", "cancelled"):
        return False
    return len(prev.audio) + new_chunks <= MAX_MERGED_SPEECH_CHUNKS


async def _handle_speech_end(
    ws: WebSocket,
    speech_buffer: list[np.ndarray],
    session_history: list[dict[str, str]],
    interrupt_event: threading.Event,
    voice: str,
    timer: TurnTimer | None = None,
    ctx: _TurnContext | None = None,
) -> None:
    """Run one turn and always write its timing record, whatever the outcome.

    Args:
        ws: Active WebSocket connection.
        speech_buffer: List of float32 chunks from the VAD window.
        session_history: Per-session conversation history (mutated in-place).
        interrupt_event: Set by the VAD loop when the user speaks during playback.
        voice: Kokoro voice preset for TTS synthesis.
        timer: Per-turn timing marks, started at VAD speech end.
        ctx: Merge bookkeeping shared with the WebSocket loop (optional).
    """
    timer = timer or TurnTimer("nosession", 0)
    try:
        await _run_turn(ws, speech_buffer, session_history, interrupt_event, voice, timer, ctx)
    except asyncio.CancelledError:
        timer.set("status", "cancelled")
        raise
    except Exception:
        timer.set("status", "error")
        raise
    finally:
        try:
            _finish_turn_timing(timer)
        except Exception:
            logger.warning("Could not finalise turn timing — continuing.", exc_info=True)


async def _run_turn(
    ws: WebSocket,
    speech_buffer: list[np.ndarray],
    session_history: list[dict[str, str]],
    interrupt_event: threading.Event,
    voice: str,
    timer: TurnTimer,
    ctx: _TurnContext | None = None,
) -> None:
    """Full STT → LLM → TTS pipeline for a completed speech segment.

    Awaits inference_lock — may be queued behind a running pipeline. If this
    task was created as an interrupt (user spoke while Maya was talking), the
    running pipeline detects interrupt_event and exits its sentence loop early,
    releasing the lock promptly.

    Conversation history is passed in as per-session state and mutated in-place:
      - user turn appended before LLM inference
      - assistant turn appended after TTS completes (or interrupt)

    VRAM protocol (n_ctx=2048, RTX 4050 6 GB):
      Phase 1 — STT:  on CUDA, load STT (~500 MB). If LLM is already resident
                      (~4.3 GB) from a prior turn, coexistence during the STT load
                      peaks at ~5.15 GB — within the 6 GB budget with n_ctx=2048.
                      On CPU (default), STT uses no VRAM and stays loaded.
      Transition:     STT is unloaded before LLM inference when it may be on the
                      GPU (MAYA_STT_UNLOAD_EACH_TURN, see config.stt_unload_each_turn).
      Phase 2 — LLM:  up to ~4.3 GB. A GPU STT is guaranteed absent.
      Phase 3 — TTS:  CPU-only (kokoro-onnx); VRAM unchanged at ~4.3 GB.

    Args:
        ws: Active WebSocket connection.
        speech_buffer: List of float32 chunks from the VAD window.
        session_history: Per-session conversation history (mutated in-place).
        interrupt_event: Set by the VAD loop when the user speaks during playback.
        voice: Kokoro voice preset for TTS synthesis (captured at speech-end time).
        timer: Per-turn timing record. Marks and counts only — never text.
        ctx: Merge bookkeeping (see _TurnContext). If the user keeps talking
            before Maya speaks, this turn is folded into the next one.
    """
    global _turns_started

    if not speech_buffer:
        timer.set("status", "empty")
        return

    # Discard utterances that are too short to contain real speech.
    if len(speech_buffer) < MIN_SPEECH_BUFFER_CHUNKS:
        timer.set("status", "discarded_short")
        logger.debug(
            "VAD: utterance too short (%d chunks, ~%dms) — discarding.",
            len(speech_buffer),
            len(speech_buffer) * 512 * 1000 // settings.audio.input_sample_rate,
        )
        return

    loop = asyncio.get_running_loop()

    # Await inference_lock — queues us if another pipeline is running.
    # If we were created as an interrupt task, the prior pipeline will detect
    # interrupt_event, exit _stream_and_play early, and release the lock promptly.
    async with inference_lock:
        # We are now the active pipeline. Reset so future speech can interrupt us.
        interrupt_event.clear()
        timer.mark("lock_acquired")
        _turns_started += 1
        timer.set("server_turn", _turns_started)  # 1 = first turn since server start
        # Lets the record flag an output-device switch during this turn: its
        # buffered audio was dropped, so its audio timing is not comparable.
        timer.set("device_switches_at_start", audio_service.device_switches)
        timer.vram("lock_acquired")

        # ------------------------------------------------------------------
        # PHASE 1: STT (CPU by default; ~500 MB VRAM if MAYA_STT_DEVICE=cuda)
        # ------------------------------------------------------------------
        await _send_json(ws, {"type": "status", "msg": "Transcribing..."})

        audio = np.concatenate(speech_buffer)
        timer.set("audio_s", round(audio.size / settings.audio.input_sample_rate, 3))

        timer.set("stt_loaded_this_turn", not stt_service.is_loaded)
        if not stt_service.is_loaded:
            timer.mark("stt_load_start")
            try:
                await loop.run_in_executor(_executor, stt_service.load)
            except ModelNotLoadedError as exc:
                logger.error("STT load failed: %s", exc)
                timer.set("status", "stt_load_failed")
                await _send_json(ws, {"type": "error", "msg": "Couldn't load speech recognition. Please try again."})
                await _send_json(ws, {"type": "status", "msg": "Listening..."})
                return
            timer.mark("stt_load_end")
            timer.vram("stt_loaded")

        timer.mark("stt_start")
        try:
            user_text: str = await loop.run_in_executor(
                _executor,
                stt_service.transcribe,
                audio,
                settings.audio.input_sample_rate,
            )
        except (ModelNotLoadedError, AudioPipelineError) as exc:
            logger.error("STT failed: %s", exc)
            timer.set("status", "stt_failed")
            await _send_json(ws, {"type": "error", "msg": "Couldn't hear you clearly. Please try again."})
            await _send_json(ws, {"type": "status", "msg": "Listening..."})
            return
        timer.mark("stt_end")
        timer.vram("stt_done")
        # Length only — the transcript text itself is never logged by timing.
        timer.set("transcript_chars", len(user_text))

        if not user_text.strip():
            logger.info("STT returned empty transcript — likely background noise.")
            timer.set("status", "empty_transcript")
            await _send_json(ws, {"type": "status", "msg": "Listening..."})
            return

        # Heard while Maya was speaking and made of her own recent words: her
        # echo got past the canceller. Drop it instead of answering herself.
        if timer.value("heard_during_playback"):
            overlap = echo_overlap(user_text, spoken_log.recent_words())
            timer.set("echo_overlap", round(overlap, 2))
            if overlap >= settings.echo.text_match:
                logger.info("Dropped a transcript of Maya's own voice (%.0f%% of words match).",
                            overlap * 100)
                timer.set("status", "echo")
                await _send_json(ws, {"type": "status", "msg": "Listening..."})
                return
            # A whole "Thank you." heard over her reply is Whisper inventing words
            # from noise or echo (see echo_service.WHISPER_STOCK_PHRASES).
            if is_whisper_stock_phrase(user_text):
                logger.info("Dropped a phrase Whisper invents on noise, heard while Maya spoke.")
                timer.set("status", "stock_phrase")
                await _send_json(ws, {"type": "status", "msg": "Listening..."})
                return

        # Prompt-injection guard: length cap + suspicious pattern logging
        user_text = _sanitize_user_text(user_text)

        # Add user turn to session history before calling LLM. Kept by identity
        # so it can be removed if this turn is merged into the next one.
        user_entry = {"role": "user", "content": user_text}
        session_history.append(user_entry)
        _trim_history(session_history, settings.llm.history_budget_chars)
        if ctx is not None:
            ctx.user_entry = user_entry

        # merge=True: this text includes the previous (silent) segment, so the
        # UI replaces that message instead of adding a second one.
        merged = (timer.value("merged_segments") or 1) > 1
        await _send_json(
            ws, {"type": "transcript", "role": "user", "text": user_text, "merge": merged}
        )
        logger.info("User said: '%s'", user_text[:80])

        # ------------------------------------------------------------------
        # TRANSITION: unload STT before the LLM when it may be on the GPU,
        # awaited to completion. torch.cuda.empty_cache() + gc.collect() run in
        # the executor so the event loop stays free during the synchronous
        # CUDA/GC calls. On CPU (auto mode) STT stays loaded: it holds no VRAM,
        # and unloading would add a model reload to the next turn.
        # ------------------------------------------------------------------
        timer.set("stt_unloaded", _stt_unload_each_turn)
        if _stt_unload_each_turn:
            timer.mark("stt_unload_start")
            await loop.run_in_executor(_executor, stt_service.unload)
            timer.mark("stt_unload_end")
            timer.vram("stt_unloaded")
            logger.info("STT unloaded before LLM inference (device=%s).", settings.stt.device)

        # ------------------------------------------------------------------
        # PHASE 2 + 3: LLM (GPU, ~4.3 GB) → TTS (CPU) → speaker
        # LLM remains loaded after this call — avoids the 3–8 s cold-load
        # cost on every subsequent turn (the dominant PCIe bottleneck).
        # ------------------------------------------------------------------
        await _send_json(ws, {"type": "status", "msg": "Thinking..."})

        timer.set("llm_cold_load", not llm_service.is_loaded)
        if not llm_service.is_loaded:
            await _send_json(ws, {"type": "status", "msg": "Loading..."})
            timer.mark("llm_load_start")
            try:
                await loop.run_in_executor(_executor, llm_service.load)
            except ModelNotLoadedError as exc:
                logger.error("LLM load failed: %s", exc)
                timer.set("status", "llm_load_failed")
                await _send_json(ws, {"type": "error", "msg": "Could not load language model."})
                await _send_json(ws, {"type": "status", "msg": "Listening..."})
                return
            timer.mark("llm_load_end")
            timer.vram("llm_loaded")

        maya_full_response: list[str] = []

        def _stream_and_play() -> int:
            """Thread: stream LLM → TTS → audio.

            Checks interrupt_event between sentences. If set, exits early so
            the inference_lock is released promptly for the interrupting user speech.

            Returns:
                Number of sentences played to speaker.
            """
            sentences_played = 0
            llm_stats: dict[str, float] = {}  # filled by generate_stream: token times + count
            timer.mark("llm_stream_start")
            timer.vram("stream_start")
            try:
                for sentence in llm_service.generate_stream(
                    user_text, session_history, stats=llm_stats
                ):
                    timer.mark("first_sentence", once=True)
                    # Check interrupt flag before each TTS call.
                    # The flag is set by the VAD loop when the user speaks.
                    if interrupt_event.is_set():
                        logger.info("TTS stream interrupted by user speech — stopping early.")
                        timer.set("interrupted", True)
                        # Drain the ring buffer so stale TTS audio stops playing immediately.
                        # The Rust callback will output silence until the buffer is empty.
                        audio_service.clear_buffer()
                        break
                    if not sentence.strip():
                        continue
                    maya_full_response.append(sentence)

                    # TTS synthesis — CPU only, no VRAM interaction.
                    # voice is captured from _handle_speech_end's parameter
                    # at speech-end time, so mid-sentence voice changes are
                    # deferred to the next utterance (expected behaviour).
                    is_first_tts = not timer.has("tts_first_start")
                    if is_first_tts:
                        timer.mark("tts_first_start")
                    audio_chunk = tts_service.synthesize(sentence, voice=voice)
                    if is_first_tts:
                        timer.mark("tts_first_end")
                        timer.set("tts_first_samples", int(audio_chunk.size))
                        timer.set(
                            "tts_first_audio_s",
                            round(audio_chunk.size / tts_service.sample_rate, 3),
                        )

                    # Re-check after TTS: the user may have started talking
                    # while this sentence was being synthesised. Queuing it
                    # now would play it over them (and defeat merging).
                    if interrupt_event.is_set():
                        logger.info("TTS stream interrupted by user speech — dropping synthesised sentence.")
                        timer.set("interrupted", True)
                        maya_full_response.pop()
                        break

                    if audio_chunk.size > 0:
                        # Only the first chunk is timed: that is what sets
                        # time-to-first-audio. The callback runs on the audio thread.
                        on_written = None
                        if sentences_played == 0:
                            on_written = lambda _n: timer.mark("first_written", once=True)  # noqa: E731
                            # Reset the Rust onset timestamp before this write
                            # (same FIFO queue, so it runs first).
                            audio_service.run_on_audio_thread(
                                lambda e: timer.set("audible_arm", audible_probe.arm(e))
                            )
                            timer.mark("first_enqueued")
                        # Pass 24 kHz audio to Rust; it resamples to device rate
                        audio_service.write_audio_chunk(
                            audio_chunk,
                            input_rate=tts_service.sample_rate,
                            on_written=on_written,
                        )
                        spoken_log.add(sentence)
                        sentences_played += 1

            except LLMError as exc:
                logger.error("LLM stream error: %s", exc)
                timer.set("llm_error", True)
            except AudioPipelineError as exc:
                logger.error("TTS error: %s", exc)
                timer.set("tts_error", True)
            except Exception:
                logger.exception("Unexpected error in _stream_and_play")
                timer.set("stream_error", True)

            timer.mark("stream_end")
            timer.vram("stream_end")
            _record_llm_stats(timer, llm_stats)
            timer.set("sentences", sentences_played)
            return sentences_played

        await _send_json(ws, {"type": "status", "msg": "Speaking..."})
        sentences_played = await loop.run_in_executor(_executor, _stream_and_play)

        if timer.value("interrupted"):
            timer.set("status", "interrupted")
        else:
            timer.set("status", "ok" if sentences_played > 0 else "no_output")
        timer.set("response_chars", sum(len(s) for s in maya_full_response))  # length only

        if ctx is not None and ctx.superseded and not timer.has("first_enqueued"):
            # The user kept talking before Maya said anything: the next turn
            # transcribes this audio together with the rest. Leave no trace.
            _remove_history_entry(session_history, ctx.user_entry)
            timer.set("status", "merged")
            logger.info("Turn merged into the next utterance (user kept talking).")
        elif maya_full_response:
            full_text = " ".join(maya_full_response)
            # Add assistant turn to session history (may be partial if interrupted)
            session_history.append({"role": "assistant", "content": full_text})
            _trim_history(session_history, settings.llm.history_budget_chars)
            await _send_json(ws, {"type": "transcript", "role": "maya", "text": full_text})
            logger.info("Maya responded (%d sentence(s)): '%s'", sentences_played, full_text[:80])
        elif not timer.value("interrupted"):
            logger.warning("LLM+TTS produced no audio output.")
            await _send_json(ws, {"type": "error", "msg": "I couldn't form a response. Please try again."})

    await _send_json(ws, {"type": "status", "msg": "Listening..."})


# ---------------------------------------------------------------------------
# WebSocket endpoint
# ---------------------------------------------------------------------------

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """Main WebSocket handler. One coroutine per connected client.

    All session state is local to this function — no shared mutable state
    between clients except the global inference_lock (which serialises GPU use)
    and _active_connections (IP rate limiter, event-loop-safe dict).

    Security:
      - Per-IP connection limit (MAX_CONNECTIONS_PER_IP).
      - Binary frame size cap (MAX_BINARY_FRAME_BYTES).
      - Text frame size cap (MAX_TEXT_FRAME_BYTES) + JSON schema validation.
      - User text sanitised via _sanitize_user_text() before LLM injection.
    """
    await websocket.accept()
    client_ip = websocket.client.host if websocket.client else "unknown"
    logger.info("WebSocket connected: %s", websocket.client)

    # Per-IP connection rate limit — reject before incrementing the counter.
    # The counter is decremented in the finally block below.
    current_count = _active_connections.get(client_ip, 0)
    if current_count >= MAX_CONNECTIONS_PER_IP:
        logger.warning("Rate limit: too many connections from %s — rejecting.", client_ip)
        await _send_json(websocket, {"type": "error", "msg": "Too many connections from your IP."})
        await websocket.close(code=1008)
        return
    _active_connections[client_ip] = current_count + 1

    await _send_json(websocket, {"type": "status", "msg": "Connected. Listening..."})

    # Per-session state
    speech_buffer: list[np.ndarray] = []
    is_speaking: bool = False

    # Conversation history — owned here, passed into _handle_speech_end each call.
    # Starting empty means each new WebSocket connection gets a fresh conversation.
    session_history: list[dict[str, str]] = []

    # Interrupt support:
    #   interrupt_event — threading.Event signalled when the user speaks during playback.
    #                     _stream_and_play checks this flag between sentences.
    #   pending_turn — the most recently created turn that was queued behind a
    #                  running pipeline. Superseded if a newer speech end arrives
    #                  (last utterance wins; its audio is merged in if Maya
    #                  never spoke for it).
    interrupt_event = threading.Event()
    pending_turn: _TurnContext | None = None
    # Most recent turn; merged into the next utterance if Maya has not
    # spoken for it yet (the user only paused). See _TurnContext.
    last_turn: _TurnContext | None = None

    def _start_turn(chunks: list[np.ndarray], timer: TurnTimer) -> None:
        """Start a turn for `chunks`, merging the previous silent turn into it."""
        nonlocal pending_turn, last_turn
        segments = 1
        prev = last_turn
        if _can_merge(prev, len(chunks)):
            chunks = prev.audio + chunks
            segments = (prev.timer.value("merged_segments") or 1) + 1
            prev.superseded = True
            prev.timer.set("merged_into_next", True)
            if prev.task is not None and prev.task.done():
                # Already finished (interrupted before speaking): undo its entry.
                _remove_history_entry(session_history, prev.user_entry)
            else:
                # Still running: make sure it stops before speaking; it removes
                # its own history entry when it sees `superseded`.
                interrupt_event.set()
            logger.info("VAD: merging with the previous utterance (%d segments).", segments)
        timer.set("merged_segments", segments)
        timer.set("utterance_chunks", len(chunks))

        # Supersede a stale queued turn. If it is still waiting for the lock,
        # cancel it (it has nothing to undo; if merged, its audio is in
        # `chunks`). If it already holds the lock, cancelling would release the
        # lock while its worker thread keeps running, so stop it cooperatively.
        if pending_turn is not None and pending_turn.task is not None \
                and not pending_turn.task.done():
            if pending_turn.timer.has("lock_acquired"):
                interrupt_event.set()
            else:
                pending_turn.task.cancel()
                logger.debug("VAD: cancelled stale pending task.")
        pending_turn = None

        ctx = _TurnContext(timer=timer, audio=chunks)
        ctx.task = asyncio.create_task(
            _handle_speech_end(
                websocket, chunks, session_history, interrupt_event,
                settings.tts.voice, timer, ctx,
            )
        )
        # Turns created while the lock is held may need superseding if the user
        # speaks again before they get to run.
        if inference_lock.locked():
            pending_turn = ctx
        last_turn = ctx

    # Timing IDs: a random short session ID (not derived from the client) and
    # a per-session turn counter. Turn ID = "<session>-<n>".
    session_id = uuid.uuid4().hex[:8]
    session_turns = 0
    # End-of-turn gate for this session; None = Smart Turn off.
    gate: EndOfTurnGate | None = None

    def _commit_turn(chunks: list[np.ndarray], end_t: float,
                     commit: TurnCommit | None = None) -> None:
        """Create the turn's timer (t0 = the VAD end) and start the turn."""
        nonlocal session_turns
        session_turns += 1
        timer = TurnTimer(session_id, session_turns, vram_reader)
        # t0 for time-to-first-audio stays the moment VAD reported the end of
        # speech, so any end-of-turn wait is included in the measured latency.
        timer.mark_at("speech_end", end_t)
        if commit is not None:
            timer.set("eot_decision", commit.decision)
            timer.set("eot_prob", None if commit.probability is None
                      else round(commit.probability, 3))
            timer.set("eot_detect_ms", None if commit.detect_ms is None
                      else round(commit.detect_ms, 1))
            timer.set("eot_wait_ms", round(commit.wait_ms))
            timer.set("eot_resumes", commit.resumes)
        timer.set("heard_during_playback", utterance_during_playback)
        timer.set("barge_checks", barge_checks)
        timer.set("barge_rejects", barge_rejects)
        timer.set("mic_gaps", mic_gaps)
        timer.set("mic_gap_max_ms", round(mic_gap_max_s * 1000))
        _reset_mic_gaps()
        _start_turn(chunks, timer)

    # Echo guards. `echo` cleans the mic stream (None = off). While Maya is
    # playing, a VAD start is only a candidate barge-in until the speech has
    # lasted barge_in_min_ms; shorter sounds are dropped.
    echo: EchoCanceller | None = None
    barge_in_chunks = max(1, round(
        settings.echo.barge_in_min_ms / 1000 * settings.audio.input_sample_rate / _CHUNK_SAMPLES))
    barge_pending = False
    utterance_during_playback = False
    # Barge-in verification (settings.echo.verify_barge_in): the running
    # Whisper check, how much of speech_buffer it covered, and an utterance
    # that ended while its check was still running (chunks, end time).
    barge_check: Future | None = None
    barge_checked_upto = 0
    barge_deferred: tuple[list[np.ndarray], float] | None = None
    barge_checks = 0
    barge_rejects = 0

    # Mic-delivery diagnostics since the last committed turn (counts and
    # durations only).
    mic_gaps = 0
    mic_gap_max_s = 0.0
    last_chunk_t: float | None = None

    def _reset_mic_gaps() -> None:
        nonlocal mic_gaps, mic_gap_max_s, barge_checks, barge_rejects
        mic_gaps, mic_gap_max_s = 0, 0.0
        barge_checks, barge_rejects = 0, 0

    def _end_utterance(captured: list[np.ndarray], end_t: float) -> None:
        """Hand a finished utterance to the end-of-turn gate, or commit it."""
        if gate is not None and len(captured) >= MIN_SPEECH_BUFFER_CHUNKS:
            # Ask Smart Turn whether this is the end of the turn or a pause;
            # decided by gate.poll() on the following chunks / timer ticks.
            gate.begin(captured, end_t)
        else:
            _commit_turn(captured, end_t)

    def _interrupt_maya(reason: str) -> None:
        """Stop the running pipeline and the queued playback."""
        interrupt_event.set()
        audio_service.clear_buffer()
        logger.info("VAD: user interrupted Maya (%s) — signalling pipeline stop.", reason)

    def _advance_barge_in() -> None:
        """Decide whether a sound heard while Maya speaks is the user.

        Called on every chunk while a candidate is open. The candidate is
        either still being spoken (speech_buffer) or already ended and waiting
        for its check (barge_deferred).
        """
        nonlocal barge_pending, barge_check, barge_checked_upto, barge_deferred
        nonlocal barge_checks, barge_rejects
        if not audio_service.is_playing:
            # Maya finished first: nothing left to protect.
            barge_pending, barge_check = False, None
            if inference_lock.locked():
                _interrupt_maya("Maya had finished speaking")
            if barge_deferred is not None:
                deferred, barge_deferred = barge_deferred, None
                _end_utterance(*deferred)
            return
        if barge_check is not None:
            if not barge_check.done():
                return
            future, barge_check = barge_check, None
            try:
                text = future.result()
            except Exception:  # noqa: BLE001 — a failed check must not stop Maya
                logger.warning("Barge-in check failed — treating the sound as noise.", exc_info=True)
                text = ""
            overlap = echo_overlap(text, spoken_log.recent_words())
            stock = is_whisper_stock_phrase(text)
            if text.strip() and overlap < settings.echo.text_match and not stock:
                barge_pending = False
                _interrupt_maya(f"verified, {len(text.split())} word(s)")
                if barge_deferred is not None:
                    deferred, barge_deferred = barge_deferred, None
                    _end_utterance(*deferred)
                return
            barge_rejects += 1
            if not text.strip():
                reason = "no words"
            elif stock:
                reason = "a phrase Whisper invents on noise"
            else:
                reason = f"{overlap:.0%} her own words"
            logger.info("VAD: sound during Maya's reply was not the user (%s) — she keeps talking.",
                        reason)
            if barge_deferred is not None:
                barge_deferred, barge_pending = None, False
            return
        if barge_deferred is not None:
            # Ended before it was long enough to check: echo or a short noise.
            logger.info("VAD: ignored a short sound while Maya was speaking.")
            barge_deferred, barge_pending = None, False
            return
        if len(speech_buffer) - barge_checked_upto < barge_in_chunks:
            return
        if not settings.echo.verify_barge_in:
            barge_pending = False
            _interrupt_maya(f"{settings.echo.barge_in_min_ms} ms of speech")
            return
        audio = np.concatenate(speech_buffer[-BARGE_CHECK_MAX_CHUNKS:])
        barge_checked_upto = len(speech_buffer)
        barge_checks += 1
        barge_check = _barge_executor.submit(
            stt_service.transcribe, audio, settings.audio.input_sample_rate)

    async def _poll_gate_on_timer() -> None:
        """Decide held turns on time even when mic chunks stop arriving."""
        expected = time.perf_counter() + TURN_POLL_INTERVAL_S
        while True:
            await asyncio.sleep(TURN_POLL_INTERVAL_S)
            now = time.perf_counter()
            if now - expected > LOOP_LAG_LOG_S:
                logger.warning("Event loop was blocked for %.2f s.", now - expected)
            expected = now + TURN_POLL_INTERVAL_S
            if gate is not None and gate.held:
                commit = gate.poll(now)
                if commit is not None:
                    _commit_turn(commit.chunks, commit.end_t, commit)

    gate_task: asyncio.Task | None = None
    echo_recorder: SessionRecorder | None = None
    # Opt-in calibration recording (MAYA_RECORD_INPUT=1); None when off.
    recorder: SessionRecorder | None = None
    if settings.audio.record_input:
        recorder = SessionRecorder(
            Path(settings.audio.record_dir) / f"{session_id}.wav",
            settings.audio.input_sample_rate,
        )

    try:
        # Per-session VAD init is inside try so the finally always decrements
        # _active_connections regardless of how the function exits.
        try:
            vad_silence_ms = settings.vad.silence_ms(turn_detector is not None)
            vad = vad_engine_factory(
                threshold=settings.vad.threshold,
                min_silence_duration_ms=vad_silence_ms,
            )
            if turn_detector is not None:
                # max_pause_ms counts from the last word; the VAD silence is
                # already part of it when the gate starts holding.
                gate = EndOfTurnGate(
                    turn_detector, _turn_executor,
                    threshold=settings.turn.threshold,
                    hold_limit_s=(settings.turn.max_pause_ms - vad_silence_ms) / 1000,
                    chunk_s=_CHUNK_SAMPLES / settings.audio.input_sample_rate,
                )
        except Exception as exc:
            logger.error("VAD init failed: %s", exc)
            await _send_json(websocket, {"type": "error", "msg": "VAD init failed. Please refresh."})
            await websocket.close()
            return  # finally still runs — counter is decremented

        if gate is not None:
            gate_task = asyncio.create_task(_poll_gate_on_timer())
        echo = echo_canceller_factory()
        if recorder is not None and echo is not None and hasattr(echo, "tap"):
            # Diagnostics: raw mic | Maya's playback as fed to AEC3 | cleaned.
            echo_recorder = SessionRecorder(
                Path(settings.audio.record_dir) / f"{session_id}.echo.wav",
                settings.audio.input_sample_rate, channels=3)
            echo.tap = lambda mic, ref, out: echo_recorder.write(np.stack([mic, ref, out], axis=1))

        while True:
            # ----------------------------------------------------------
            # 1. Receive the next message from the browser.
            #    Binary = raw Float32 PCM from the mic AudioWorklet.
            #    Text   = JSON control frame (reserved for future use).
            # ----------------------------------------------------------
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                # Calling receive() again would raise; end the session cleanly.
                logger.info("WebSocket disconnected: %s", websocket.client)
                break

            if "bytes" in message and message["bytes"]:
                raw = message["bytes"]
                # Reject oversized binary frames before touching numpy.
                # Normal mic chunk: 512 samples × 4 bytes = 2,048 bytes.
                if len(raw) > MAX_BINARY_FRAME_BYTES:
                    logger.warning(
                        "Oversized binary frame (%d bytes) from %s — dropped.",
                        len(raw), websocket.client,
                    )
                    continue
                # .copy() ensures we own this buffer (WebSocket may reuse it)
                audio_chunk = np.frombuffer(raw, dtype=np.float32).copy()

            elif "text" in message and message["text"]:
                raw_text = message["text"]
                # Reject oversized text frames
                if len(raw_text) > MAX_TEXT_FRAME_BYTES:
                    logger.warning(
                        "Oversized text frame (%d chars) from %s — dropped.",
                        len(raw_text), websocket.client,
                    )
                    continue
                # Validate JSON schema: must be a dict with a "type" field
                try:
                    ctrl = json.loads(raw_text)
                    if not isinstance(ctrl, dict) or "type" not in ctrl:
                        raise ValueError("Expected JSON object with 'type' key")
                    logger.debug("Control frame: type=%s", ctrl.get("type"))

                    # Control frames reserved for future use
                    logger.debug("Control frame received: type=%s", ctrl.get("type"))

                except (json.JSONDecodeError, ValueError) as exc:
                    logger.warning(
                        "Malformed control frame from %s: %s", websocket.client, exc
                    )
                continue
            else:
                continue

            if audio_chunk.size == 0:
                continue
            arrived = time.perf_counter()
            if last_chunk_t is not None and arrived - last_chunk_t > MIC_GAP_LOG_S:
                gap = arrived - last_chunk_t
                mic_gaps += 1
                mic_gap_max_s = max(mic_gap_max_s, gap)
                logger.warning("Mic audio gap: no chunk from the browser for %.2f s.", gap)
            last_chunk_t = arrived
            if echo is not None:
                audio_chunk = echo.process(audio_chunk, arrived)
            # Recorded after echo cancellation: exactly what the VAD hears.
            if recorder is not None:
                recorder.write(audio_chunk)

            # ----------------------------------------------------------
            # 2. Volume metric → frontend visualiser
            # ----------------------------------------------------------
            volume = float(np.mean(np.abs(audio_chunk)))
            await _send_json(websocket, {"type": "viz", "vol": volume})

            # ----------------------------------------------------------
            # 3. VAD processing
            # ----------------------------------------------------------
            speech_status = vad.process_chunk(audio_chunk)
            if barge_deferred is not None and not speech_status:
                _advance_barge_in()

            resumed: list[np.ndarray] = []
            if gate is not None and gate.held:
                if speech_status and "start" in speech_status:
                    # The user kept talking: continue the held utterance.
                    resumed = gate.resume()
                else:
                    gate.add_silence(audio_chunk)
                    commit = gate.poll()
                    if commit is not None:
                        _commit_turn(commit.chunks, commit.end_t, commit)

            if speech_status and "start" in speech_status:
                playing = audio_service.is_playing
                if not resumed:
                    utterance_during_playback = playing
                if barge_deferred is not None:
                    # The sound resumed while its check runs: one candidate.
                    resumed = barge_deferred[0] + resumed
                    barge_deferred = None
                elif playing:
                    # Maya is talking: only a candidate until it is long
                    # enough and (if verifying) transcribes as the user.
                    barge_pending = True
                    barge_check, barge_checked_upto = None, 0
                elif inference_lock.locked():
                    # Maya is still thinking: stop that pipeline; the new
                    # speech is processed once the lock is released.
                    interrupt_event.set()
                    logger.info("VAD: user spoke while Maya was thinking — signalling pipeline stop.")
                logger.info("VAD: speech start detected.")
                is_speaking = True
                speech_buffer = resumed + [audio_chunk]

            elif speech_status and "end" in speech_status:
                # t0 for time-to-first-audio: the moment VAD reports end of speech.
                end_t = time.perf_counter()
                logger.info("VAD: speech end detected. %d chunks buffered.", len(speech_buffer))
                is_speaking = False
                captured_buffer = speech_buffer.copy()
                speech_buffer = []
                if barge_pending and audio_service.is_playing:
                    # Still unconfirmed: wait for its check (or drop it).
                    barge_deferred = (captured_buffer, end_t)
                    _advance_barge_in()
                    continue
                barge_pending = False
                _end_utterance(captured_buffer, end_t)

            elif is_speaking:
                speech_buffer.append(audio_chunk)
                if barge_pending:
                    _advance_barge_in()

                # Anti-OOM guard: 500 × 512 samples @ 16kHz = ~16 seconds
                if len(speech_buffer) > MAX_SPEECH_BUFFER_CHUNKS:
                    logger.warning(
                        "VAD safety: speech buffer exceeded %ds. Force-flushing.",
                        MAX_SPEECH_BUFFER_CHUNKS * _CHUNK_SAMPLES // settings.audio.input_sample_rate,
                    )
                    # Force-flushed turn: t0 is the flush, not a real end of speech.
                    session_turns += 1
                    timer = TurnTimer(session_id, session_turns, vram_reader)
                    timer.mark("speech_end")
                    timer.set("forced_flush", True)
                    captured_buffer = speech_buffer.copy()
                    speech_buffer = []
                    # Keep is_speaking True: the VAD is still inside the same
                    # utterance and will not report a new "start". Before, the
                    # rest of the sentence was silently dropped here.
                    _start_turn(captured_buffer, timer)

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected: %s", websocket.client)
    except Exception as exc:
        logger.exception("Unexpected WebSocket session error for %s", websocket.client)
        await _send_json(websocket, {"type": "error", "msg": "Server error. Please reconnect."})
    finally:
        # Decrement IP connection counter — always runs, even on early return from VAD init
        count = _active_connections.get(client_ip, 1)
        if count <= 1:
            _active_connections.pop(client_ip, None)
        else:
            _active_connections[client_ip] = count - 1
        # Hang-up: Maya stops now, not at the end of her reply. The running
        # pipeline exits at its next sentence; queued audio is dropped.
        interrupt_event.set()
        audio_service.clear_buffer()
        if recorder is not None:
            recorder.close()
        if echo_recorder is not None:
            echo_recorder.close()
        if gate_task is not None:
            gate_task.cancel()
        if echo is not None:
            echo.close()
        if gate is not None:
            gate.cancel()
        # Cancel any pending interrupt task to avoid it running after disconnect
        if pending_turn is not None and pending_turn.task is not None \
                and not pending_turn.task.done():
            pending_turn.task.cancel()
        try:
            await websocket.close()
        except Exception:
            pass
        logger.info("WebSocket session closed: %s", websocket.client)


# ---------------------------------------------------------------------------
# Entry point — allows: python -m maya_core.src.main  OR  python maya_core/src/main.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run(
        "src.main:app",
        host=settings.host,
        port=settings.websocket_port,
        reload=False,  # Reload incompatible with lifespan + heavy models
        log_level=settings.log_level.lower(),
    )
