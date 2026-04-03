# Project Maya — Implementation Plan v2

## Goal

Replace Mini-Omni2 with a **3-stage pipeline** (STT → LLM → TTS) that produces natural, humanised female speech with therapeutic conversational style, and make the entire system **operational end-to-end** on an RTX 4050 (6GB VRAM).

---

## Model Recommendation

### Why Replace Mini-Omni2?

Mini-Omni2 is a research prototype that bundles Whisper + custom GPT + SNAC codec into a single model. The result is:
- Robotic, monotone voice output (SNAC codec is not expressive)
- No control over voice personality, gender, or age
- No emotional nuance (no pauses, breathing, warmth)
- ~3.3GB checkpoint with mediocre quality

A **pipeline approach** (separate STT, LLM, TTS) gives full control over each stage and dramatically better output quality.

### Recommended Pipeline

```mermaid
graph LR
    MIC["🎤 Browser Mic<br/>16kHz PCM"] --> STT["faster-whisper<br/>(small, INT8)<br/>~500MB VRAM"]
    STT -- "transcript text" --> LLM["Qwen 2.5 7B<br/>(Q4_K_M GGUF)<br/>~4.5GB VRAM"]
    LLM -- "streaming text" --> CHUNK["Text Chunker<br/>(sentence splitter)"]
    CHUNK -- "sentence" --> TTS["Kokoro-82M<br/>(ONNX, CPU)<br/>0 VRAM"]
    TTS -- "24kHz float32" --> RUST["Rust AudioEngine<br/>(resample + play)"]
    RUST --> SPK["🔊 Speaker"]

    style STT fill:#4a9eff,color:#fff
    style LLM fill:#ff6b6b,color:#fff
    style TTS fill:#51cf66,color:#fff
    style RUST fill:#ff922b,color:#fff
```

---

### VRAM Budget (6GB Total)

The key insight: **STT and LLM never run simultaneously.** STT transcribes while the user speaks; LLM generates while the user listens. We can **sequentially unload/load** models to reuse the same VRAM.

| Phase | Model Loaded | VRAM Used | Notes |
|---|---|---|---|
| **Listening** | faster-whisper (small, INT8) | ~500 MB | Transcribing user speech |
| **Transition** | Unload whisper, load Qwen | ~200ms | `del model; torch.cuda.empty_cache()` |
| **Thinking** | Qwen 2.5 7B (Q4_K_M, all layers GPU) | ~4.5 GB | Full GPU speed, ~80-100 tok/s |
| **Speaking** | Kokoro-82M on CPU | 0 VRAM | Qwen can stay loaded or unload |

> [!TIP]
> **Peak VRAM: ~4.5 GB** — well within 6GB. No partial offloading needed. Both models get full GPU when it's their turn.

**Fallback plan**: If sequential loading adds too much latency, we can keep both loaded with Qwen partially offloaded (`n_gpu_layers=20`, ~3GB) + whisper small INT8 (~500MB) = ~3.5GB total. This sacrifices some LLM speed but eliminates swap time.

---

### Model Details

#### 1. STT — faster-whisper (small, INT8)
- **Why**: 2-6× faster than OpenAI whisper, CTranslate2 backend, excellent accuracy
- **VRAM**: ~500MB (small model, INT8 quantisation)
- **Latency**: Real-time factor ~0.1x (10s of audio → ~1s to transcribe)
- **Install**: `pip install faster-whisper`

#### 2. LLM — Qwen 2.5 7B Instruct (Q4_K_M GGUF)
- **Why**: Best quality-per-parameter for conversation/roleplay at this size, strong system prompt adherence, excellent reasoning
- **Why not 3B**: Loses therapeutic persona consistency in multi-turn dialogue, becomes repetitive
- **VRAM**: ~4.5GB (Q4_K_M, all layers GPU-offloaded)
- **Speed**: ~80-100 tok/s on RTX 4050 (full GPU offload)
- **Context**: 4096 tokens (~3000 words of conversation history)
- **Install**: `pip install llama-cpp-python` (with CUDA), download GGUF from HuggingFace
- **System prompt**: Therapist persona — warm, empathetic, mid-20s female, uses natural language with filler words ("I see...", "Hmm, that's really...", "You know what...")

#### 3. TTS — Kokoro-82M (ONNX, CPU)
- **Why**: Top-ranked TTS despite tiny 82M size, beautiful female voice presets, runs entirely on CPU (frees VRAM for LLM), near real-time inference
- **Voice**: `af_bella` (warm, pleasant American female) or `af_nicole` (dynamic, expressive) — can blend voices for custom tone
- **VRAM**: **0** — runs on CPU via ONNX Runtime
- **Latency**: Near real-time on CPU (~0.5-1.5x real-time factor)
- **Output**: 24kHz audio
- **Install**: `pip install kokoro-onnx` + `espeak-ng` system dependency
- **Why not Orpheus**: 3B parameters, needs ~15GB VRAM standard — doesn't fit. Kokoro's voice quality is comparable for clean, warm speech.

---

## Architecture Changes

### Current Flow (Mini-Omni2)
```
Browser mic → WS binary → VAD → temp WAV → OmniInference(whisper+gpt+snac) → pitch_shift → speaker
```

### New Flow (Pipeline)
```
Browser mic → WS binary → VAD → faster-whisper STT → text
                                  → Qwen 2.5 LLM (streaming) → text chunks
                                  → Kokoro TTS (per chunk) → 24kHz audio
                                  → Rust resample (24→48kHz) → speaker
```

### Key Differences
1. **No more pitch shifting** — Kokoro has native female voices
2. **No more temp WAV files** — faster-whisper accepts numpy arrays directly
3. **Streaming response** — LLM text streams sentence-by-sentence into TTS, reducing time-to-first-audio
4. **Resampling in Rust** — high-performance 24kHz→device-rate conversion via `rubato` crate
5. **Text also sent to frontend** — transcript of both user and Maya shown in UI

---

## Proposed Changes

### Phase 1: Infrastructure & Hygiene

#### [MODIFY] [.gitignore](file:///d:/Main/Project%20Polymath/Python/Maya/.gitignore)
- Add: `*.log`, `*.txt` build logs, `checkpoint/` (large model weights), `*.pth`, `*.pt`

#### [MODIFY] [config.py](file:///d:/Main/Project%20Polymath/Python/Maya/maya_core/src/config.py)
- Make `checkpoint_dir` read from env var `MAYA_CHECKPOINT_DIR`
- Add new config fields: `stt_model`, `llm_model_path`, `tts_voice`, `tts_speed`
- Remove Mini-Omni2-specific config

#### [MODIFY] [main.py](file:///d:/Main/Project%20Polymath/Python/Maya/maya_core/src/main.py)
- Add `uvicorn.run()` block at bottom so `python -m maya_core.src.main` works
- Remove `librosa` import and pitch-shift logic entirely
- Update WS protocol to also send `{type: "transcript", role: "user"|"maya", text: str}`

#### [NEW] `maya_core/src/__init__.py`
#### [NEW] `maya_core/src/model/__init__.py`
#### [NEW] `maya_core/src/services/__init__.py`

#### Git: Initial commit of all current work

---

### Phase 2: STT Service (faster-whisper)

#### [NEW] [stt_service.py](file:///d:/Main/Project%20Polymath/Python/Maya/maya_core/src/services/stt_service.py)
- `STTService` class wrapping faster-whisper
- `transcribe(audio: np.ndarray, sr: int) -> str` — accepts numpy, returns text
- Loads model on first call, caches it
- `unload()` method for sequential memory management
- Uses `compute_type="int8"`, `beam_size=1` for speed

#### [NEW] [test_stt.py](file:///d:/Main/Project%20Polymath/Python/Maya/maya_core/tests/test_stt.py)
- Unit tests with mocked whisper model

---

### Phase 3: LLM Service (Qwen 2.5 via llama-cpp-python)

#### [NEW] [llm_service.py](file:///d:/Main/Project%20Polymath/Python/Maya/maya_core/src/services/llm_service.py)
- `LLMService` class wrapping llama-cpp-python
- `generate_stream(user_text: str) -> Generator[str]` — yields text chunks (sentences)
- Manages conversation history (system prompt + last N turns, within 4096 context)
- Built-in sentence chunker: accumulates tokens until `.` `?` `!` `...` then yields
- `load()` / `unload()` for GPU memory management
- Therapist system prompt baked in

#### [NEW] [test_llm.py](file:///d:/Main/Project%20Polymath/Python/Maya/maya_core/tests/test_llm.py)
- Unit tests with mocked Llama model

---

### Phase 4: TTS Service (Kokoro-82M)

#### [NEW] [tts_service.py](file:///d:/Main/Project%20Polymath/Python/Maya/maya_core/src/services/tts_service.py)
- `TTSService` class wrapping kokoro-onnx
- `synthesize(text: str) -> np.ndarray` — returns 24kHz float32 audio
- Configurable voice preset (`af_bella` default)
- Runs on CPU — no GPU interaction
- Pre-loaded at startup (tiny model, ~100MB RAM)

#### [NEW] [test_tts.py](file:///d:/Main/Project%20Polymath/Python/Maya/maya_core/tests/test_tts.py)
- Unit tests with mocked kokoro model

---

### Phase 5: Rust Audio Engine — Resampling + Zero-Copy

#### [MODIFY] [Cargo.toml](file:///d:/Main/Project%20Polymath/Python/Maya/maya_audio/Cargo.toml)
- Add `rubato = "0.14"` for high-quality sample rate conversion

#### [MODIFY] [lib.rs](file:///d:/Main/Project%20Polymath/Python/Maya/maya_audio/src/lib.rs)
- Add `write_resampled(data: Vec<f32>, input_rate: u32)` method
  - Uses rubato's `SincFixedIn` resampler (24kHz → device sample rate)
  - Caches the resampler instance (same ratio every call)
- Add `write_numpy(data: &PyArray1<f32>)` method using the `numpy` crate (already in Cargo.toml)
  - Zero-copy: reads directly from numpy's memory, no `.tolist()` conversion
- Expose device sample rate to Python: `fn device_sample_rate(&self) -> u32`

---

### Phase 6: Wire Everything Together

#### [MODIFY] [main.py](file:///d:/Main/Project%20Polymath/Python/Maya/maya_core/src/main.py) — Major Rewrite
Replace the inference pipeline in the WebSocket handler:

```python
# OLD: speech_buffer → InferenceEngine → pitch_shift → audio_service
# NEW:
async def handle_speech_end(speech_buffer, websocket):
    # 1. Concatenate speech buffer
    audio = np.concatenate(speech_buffer)
    
    # 2. STT: audio → text
    await send_json(ws, {"type": "status", "msg": "Thinking..."})
    user_text = await run_in_executor(stt_service.transcribe, audio, 16000)
    await send_json(ws, {"type": "transcript", "role": "user", "text": user_text})
    
    # 3. LLM: text → streaming response
    # 4. TTS: each sentence → audio chunk → speaker
    for sentence in llm_service.generate_stream(user_text):
        await send_json(ws, {"type": "transcript", "role": "maya", "text": sentence})
        audio_chunk = tts_service.synthesize(sentence)
        audio_service.write_audio_chunk(audio_chunk)  # Rust resamples internally
    
    await send_json(ws, {"type": "status", "msg": "Listening..."})
```

#### [MODIFY] [audio_service.py](file:///d:/Main/Project%20Polymath/Python/Maya/maya_core/src/services/audio_service.py)
- Use `write_numpy()` or `write_resampled()` instead of `write(data.tolist())`
- Pass `input_rate=24000` so Rust handles resampling

#### [DELETE] [inference.py](file:///d:/Main/Project%20Polymath/Python/Maya/maya_core/src/model/inference.py)
- No longer needed — replaced by STT + LLM + TTS services

#### [MODIFY] [requirements.txt](file:///d:/Main/Project%20Polymath/Python/Maya/maya_core/requirements.txt)
- Remove: `litgpt`, `snac`, `openai-whisper`, `librosa`
- Add: `faster-whisper`, `llama-cpp-python`, `kokoro-onnx`

---

### Phase 7: Model Download & Setup

#### [MODIFY] [download_model.py](file:///d:/Main/Project%20Polymath/Python/Maya/maya_core/scripts/download_model.py)
- Replace Mini-Omni2 download with:
  1. faster-whisper `small` model (auto-downloaded by library)
  2. Qwen 2.5 7B Q4_K_M GGUF from HuggingFace
  3. Kokoro-82M ONNX model (auto-downloaded by library)
  4. eSpeak-NG installation check

---

## WS Protocol Update

| Direction | Type | Payload | Description |
|---|---|---|---|
| Server → Client | `viz` | `{vol: float}` | Volume level (unchanged) |
| Server → Client | `status` | `{msg: string}` | Status text (unchanged) |
| Server → Client | `transcript` | `{role: "user"\|"maya", text: string}` | **NEW**: Conversation text |
| Server → Client | `error` | `{msg: string}` | Error notice (unchanged) |
| Client → Server | binary | `Float32Array` | Mic PCM (unchanged) |

---

## File Inventory After All Changes

```
maya_core/
├── src/
│   ├── __init__.py                    [NEW]
│   ├── config.py                      [MODIFIED]
│   ├── main.py                        [MODIFIED - major rewrite]
│   ├── model/
│   │   ├── __init__.py                [NEW]
│   │   └── vad.py                     [UNCHANGED]
│   │   └── inference.py               [DELETED]
│   └── services/
│       ├── __init__.py                [NEW]
│       ├── audio_service.py           [MODIFIED]
│       ├── stt_service.py             [NEW]
│       ├── llm_service.py             [NEW]
│       └── tts_service.py             [NEW]
├── tests/
│   ├── conftest.py                    [MODIFIED]
│   ├── test_vad.py                    [UNCHANGED]
│   ├── test_websocket.py              [MODIFIED]
│   ├── test_stt.py                    [NEW]
│   ├── test_llm.py                    [NEW]
│   └── test_tts.py                    [NEW]
├── scripts/
│   ├── download_model.py              [MODIFIED]
│   └── stress_test.py                 [UNCHANGED]
└── requirements.txt                   [MODIFIED]

maya_audio/
├── Cargo.toml                         [MODIFIED - add rubato]
└── src/
    └── lib.rs                         [MODIFIED - resampling + zero-copy]

maya_ui/                               [UNCHANGED for now - UI later]
```

---

## Execution Order

```mermaid
gantt
    title Maya Pipeline Implementation
    dateFormat X
    axisFormat %s
    
    section Phase 1
    Git init + hygiene fixes           :p1, 0, 1
    
    section Phase 2  
    STT Service (faster-whisper)       :p2, 1, 2
    
    section Phase 3
    LLM Service (Qwen 2.5)            :p3, 2, 3
    
    section Phase 4
    TTS Service (Kokoro)               :p4, 3, 4
    
    section Phase 5
    Rust resampling + zero-copy        :p5, 4, 5
    
    section Phase 6
    Wire pipeline + rewrite main.py    :p6, 5, 6
    
    section Phase 7
    Model download + E2E test          :p7, 6, 7
```

---

## Verification Plan

### Automated Tests
- `pytest maya_core/tests/ -v` — all existing + new tests pass
- Each service tested in isolation with mocked model backends
- Integration test: send noise bytes → expect transcript + status messages

### Manual End-to-End Test
1. Start backend: `python -m maya_core.src.main`
2. Start frontend: `cd maya_ui && npm run dev`
3. Open browser → click "Connect" → speak → verify:
   - User speech transcribed correctly (transcript message in WS)
   - Maya responds with natural female voice through speakers
   - Response text appears in WS transcript messages
   - Audio plays at correct speed (no chipmunk / slow-motion)
4. Verify VRAM usage with `nvidia-smi` during conversation

### Audio Quality Verification
- Confirm Kokoro `af_bella` voice sounds warm and natural
- Verify no clicks/pops at chunk boundaries (OLA buffering)
- Verify resampled audio (24kHz→48kHz) has no aliasing artifacts
