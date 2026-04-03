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
  RECV text:   JSON control messages {\"type\": \"control\", \"action\": \"...\"}
  SEND text:   JSON frames:
               {\"type\": \"viz\",        \"vol\": float}      — volume for UI animation
               {\"type\": \"status\",     \"msg\": str}        — status text update
               {\"type\": \"transcript\", \"role\": str,       — user/maya text (NEW)
                                         \"text\": str}
               {\"type\": \"error\",      \"msg\": str}        — non-fatal error notice

VRAM Protocol (sequential GPU loading on RTX 4050, 6GB):
  Listening phase: STT model on GPU (~500 MB)
  On speech_end: unload STT → load LLM (~4.5 GB)
  LLM streams → TTS runs on CPU (~0 VRAM)
  After response: LLM stays loaded, STT lazy-reloads on next speech end
"""

import asyncio
import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from src.config import settings
from src.exceptions import AudioPipelineError, LLMError, MayaError, ModelNotLoadedError
from src.model.vad import VADEngine
from src.services.audio_service import AudioService
from src.services.llm_service import LLMService
from src.services.stt_service import STTService
from src.services.tts_service import TTSService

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

# ---------------------------------------------------------------------------
# Constants
# Anti-OOM guard: 500 chunks × 512 samples @ 16kHz = 16 seconds max recording
# ---------------------------------------------------------------------------
MAX_SPEECH_BUFFER_CHUNKS: int = 500  # ~16s @ 512 samples/chunk @ 16kHz


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: initialise and teardown all services."""
    global audio_service, vad_engine_factory, stt_service, llm_service, tts_service

    logger.info("=" * 60)
    logger.info("Initialising Maya Core (STT + LLM + TTS pipeline)...")
    logger.info("=" * 60)

    # Audio output
    audio_service = AudioService()
    audio_service.start()

    # VAD — load the Silero model once; instantiate per-session
    from src.model.vad import VADEngine as _VAD  # noqa: PLC0415
    vad_engine_factory = _VAD

    # Services — created here but models loaded lazily on first use
    stt_service = STTService(
        model_size=settings.stt.model_size,
        compute_type=settings.stt.compute_type,
        device=settings.stt.device,
        beam_size=settings.stt.beam_size,
        language=settings.stt.language,
    )

    llm_service = LLMService(
        model_path=settings.llm.model_path,
        n_gpu_layers=settings.llm.n_gpu_layers,
        n_ctx=settings.llm.n_ctx,
        max_tokens=settings.llm.max_tokens,
        temperature=settings.llm.temperature,
        top_p=settings.llm.top_p,
        max_history_turns=settings.llm.max_history_turns,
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
        logger.info("Pre-loading STT model (GPU, ~500MB VRAM)...")
        stt_service.load()
        logger.info("STT loaded. Device VRAM: ~500 MB.")
    except ModelNotLoadedError as exc:
        logger.error("STT pre-load failed (non-fatal): %s", exc)

    logger.info("Maya Core ready. Listening on ws://%s:%d/ws", settings.host, settings.websocket_port)
    yield

    logger.info("Shutting down Maya Core...")
    audio_service.stop()
    stt_service.unload()
    llm_service.unload()
    tts_service.unload()
    logger.info("Shutdown complete.")


app = FastAPI(title="Maya Core", version="2.0.0", lifespan=lifespan)

# CORS — allow both Vite dev server and any localhost port in development
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",  # Vite default
        "http://localhost:3000",  # Alternative React dev port
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _send_json(ws: WebSocket, payload: dict) -> None:
    """Send a JSON control frame to the frontend. Swallows errors if WS is gone."""
    try:
        await ws.send_text(json.dumps(payload))
    except Exception:
        pass  # WS already closed; nothing further to do


async def _handle_speech_end(
    ws: WebSocket,
    speech_buffer: list[np.ndarray],
) -> None:
    """Full STT → LLM → TTS pipeline for a completed speech segment.

    This coroutine:
    1. Concatenates the speech buffer and runs STT (GPU).
    2. Sends the transcript to the frontend.
    3. Streams LLM response sentence-by-sentence.
    4. For each sentence: runs TTS (CPU) and plays audio via Rust engine.
    5. Sends each TTS sentence as a transcript frame to the frontend.

    Args:
        ws: Active WebSocket connection.
        speech_buffer: List of float32 chunks from the VAD window.
    """
    if not speech_buffer:
        return

    loop = asyncio.get_event_loop()

    # ------------------------------------------------------------------
    # STEP 1: STT — audio → text
    # ------------------------------------------------------------------
    await _send_json(ws, {"type": "status", "msg": "Transcribing..."})

    try:
        audio = np.concatenate(speech_buffer)

        # STT is blocking; run in thread pool
        user_text: str = await loop.run_in_executor(
            _executor,
            stt_service.transcribe,
            audio,
            settings.audio.input_sample_rate,
        )
    except (ModelNotLoadedError, AudioPipelineError) as exc:
        logger.error("STT failed: %s", exc)
        await _send_json(ws, {"type": "error", "msg": "Couldn't hear you clearly. Please try again."})
        await _send_json(ws, {"type": "status", "msg": "Listening..."})
        return

    if not user_text.strip():
        logger.info("STT returned empty transcript — likely background noise.")
        await _send_json(ws, {"type": "status", "msg": "Listening..."})
        return

    # Send user transcript to frontend
    await _send_json(ws, {"type": "transcript", "role": "user", "text": user_text})
    logger.info("User said: '%s'", user_text[:80])

    # ------------------------------------------------------------------
    # STEP 2 + 3: LLM + TTS — stream sentences, play each one as received
    # LLM runs on GPU; TTS runs on CPU simultaneously (different hardware).
    # We still serialize under inference_lock because LLM needs full GPU.
    # ------------------------------------------------------------------
    await _send_json(ws, {"type": "status", "msg": "Thinking..."})

    if inference_lock.locked():
        await _send_json(ws, {"type": "status", "msg": "Maya is busy, please wait..."})
        return

    async with inference_lock:
        # Ensure LLM is loaded (load if not already, unloading STT if needed)
        if not llm_service.is_loaded:
            await _send_json(ws, {"type": "status", "msg": "Loading..."})
            stt_service.unload()  # Free ~500MB VRAM before loading ~4.5GB LLM
            try:
                await loop.run_in_executor(_executor, llm_service.load)
            except ModelNotLoadedError as exc:
                logger.error("LLM load failed: %s", exc)
                await _send_json(ws, {"type": "error", "msg": "Could not load language model."})
                await _send_json(ws, {"type": "status", "msg": "Listening..."})
                return

        # Stream LLM sentences → TTS → speaker
        # LLM generate_stream is a generator of sentences (blocking).
        # We run it in an executor to keep the event loop free.
        # For each sentence yielded: synthesize with TTS and play immediately.
        maya_full_response: list[str] = []

        def _stream_and_play() -> int:
            """Thread: stream LLM→TTS→audio. Returns number of sentences played."""
            sentences_played = 0
            try:
                for sentence in llm_service.generate_stream(user_text):
                    if not sentence.strip():
                        continue
                    maya_full_response.append(sentence)

                    # TTS synthesis (CPU — no VRAM interaction)
                    audio_chunk = tts_service.synthesize(sentence)

                    if audio_chunk.size > 0:
                        # Pass 24kHz audio to Rust; it resamples to device rate
                        audio_service.write_audio_chunk(
                            audio_chunk,
                            input_rate=tts_service.sample_rate,
                        )
                        sentences_played += 1

            except LLMError as exc:
                logger.error("LLM stream error: %s", exc)
            except AudioPipelineError as exc:
                logger.error("TTS error: %s", exc)
            except Exception as exc:
                logger.exception("Unexpected error in stream_and_play")

            return sentences_played

        sentences_played = await loop.run_in_executor(_executor, _stream_and_play)

        # Send full Maya response as a single transcript frame after completion.
        # We collect all sentences then send once to avoid spamming the WS.
        if maya_full_response:
            full_text = " ".join(maya_full_response)
            await _send_json(ws, {"type": "transcript", "role": "maya", "text": full_text})
            logger.info("Maya responded (%d sentence(s)): '%s'", sentences_played, full_text[:80])
        else:
            logger.warning("LLM+TTS produced no audio output.")
            await _send_json(ws, {"type": "error", "msg": "I couldn't form a response. Please try again."})

    await _send_json(ws, {"type": "status", "msg": "Listening..."})


# ---------------------------------------------------------------------------
# WebSocket endpoint
# ---------------------------------------------------------------------------

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """Main WebSocket handler. One coroutine per connected client.

    State is fully per-session (no shared mutable state between clients).
    """
    await websocket.accept()
    logger.info("WebSocket connected: %s", websocket.client)
    await _send_json(websocket, {"type": "status", "msg": "Connected. Listening..."})

    # Per-session state
    speech_buffer: list[np.ndarray] = []
    is_speaking: bool = False

    # Per-session VAD (stateful model — must not be shared between clients)
    try:
        vad = vad_engine_factory()
    except Exception as exc:
        logger.error("VAD init failed: %s", exc)
        await _send_json(websocket, {"type": "error", "msg": "VAD init failed. Please refresh."})
        await websocket.close()
        return

    try:
        while True:
            # ----------------------------------------------------------
            # 1. Receive the next message from the browser.
            #    Binary = raw Float32 PCM from the mic AudioWorklet.
            #    Text   = JSON control frame (reserved for future use).
            # ----------------------------------------------------------
            message = await websocket.receive()

            if "bytes" in message and message["bytes"]:
                # .copy() ensures we own this buffer (WebSocket may reuse it)
                audio_chunk = np.frombuffer(message["bytes"], dtype=np.float32).copy()
            elif "text" in message and message["text"]:
                logger.debug("Received text frame: %s", message["text"][:120])
                continue
            else:
                continue

            if audio_chunk.size == 0:
                continue

            # ----------------------------------------------------------
            # 2. Volume metric → frontend visualiser
            # ----------------------------------------------------------
            volume = float(np.mean(np.abs(audio_chunk)))
            await _send_json(websocket, {"type": "viz", "vol": volume})

            # ----------------------------------------------------------
            # 3. VAD processing
            # ----------------------------------------------------------
            speech_status = vad.process_chunk(audio_chunk)

            if speech_status and "start" in speech_status:
                logger.info("VAD: speech start detected.")
                is_speaking = True
                speech_buffer = [audio_chunk]

            elif speech_status and "end" in speech_status:
                logger.info("VAD: speech end detected. %d chunks buffered.", len(speech_buffer))
                is_speaking = False
                captured_buffer = speech_buffer.copy()
                speech_buffer = []

                # Run the full pipeline asynchronously (does not block VAD loop)
                asyncio.create_task(_handle_speech_end(websocket, captured_buffer))

            elif is_speaking:
                speech_buffer.append(audio_chunk)

                # Anti-OOM guard: 500 × 512 samples @ 16kHz = ~16 seconds
                if len(speech_buffer) > MAX_SPEECH_BUFFER_CHUNKS:
                    logger.warning(
                        "VAD safety: speech buffer exceeded %ds. Force-flushing.",
                        MAX_SPEECH_BUFFER_CHUNKS * 512 // 16000,
                    )
                    is_speaking = False
                    captured_buffer = speech_buffer.copy()
                    speech_buffer = []
                    asyncio.create_task(_handle_speech_end(websocket, captured_buffer))

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected: %s", websocket.client)
    except Exception as exc:
        logger.exception("Unexpected WebSocket session error for %s", websocket.client)
        await _send_json(websocket, {"type": "error", "msg": "Server error. Please reconnect."})
    finally:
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
