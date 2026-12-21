# Claude.md — Engineering Standards & Self-Governance Protocol

> **Purpose**: This is a binding reference document. Every line of code written, every architectural
> decision made, and every test produced must comply with the standards defined here. Deviations
> require explicit justification documented inline. This document is NOT aspirational — it is
> operational. Read before coding. Verify after coding.

---

## 0. ANTI-HALLUCINATION PROTOCOL

### 0.1 — Before Writing ANY Code

- [ ] **Verify the file exists** before editing. Use `view_file` or `list_dir`. Never assume.
- [ ] **Read the actual current content** of files you intend to modify. Stale mental models kill.
- [ ] **Check imports exist** — if you reference a module, class, or function, confirm it exists in the codebase. Don't invent APIs.
- [ ] **Check library APIs** — if using a third-party library, verify the function signature is real. When in doubt, search PyPI/docs/source. Do NOT guess parameter names or return types.
- [ ] **Check VRAM/memory math** — always show arithmetic. "It should fit" is not engineering.

### 0.2 — While Writing Code

- Never generate code that references a file, class, method, or config key that doesn't exist yet unless you are creating it in the same changeset.
- If a function signature is uncertain, write a `# TODO: verify API` comment and resolve it before finalising.
- If you write a path string, verify it's correct for the OS (Windows: backslash in filesystem, forward slash in URLs).
- Do not silently swallow exceptions. Every `except` must log or re-raise with context.
- Do not use `print()` in production code. Use `logging`.

### 0.3 — After Writing Code

Run the **POST-TASK VERIFICATION CHECKLIST** (Section 11) before declaring work complete.

---

## 1. CODE QUALITY STANDARDS

### 1.1 — Python

```
Target: Python 3.10+ (match .venv version)
Formatter: N/A (manual consistency)
Type hints: MANDATORY on all function signatures (params + return)
Docstrings: MANDATORY on all public classes and methods (Google style)
Line length: 100 chars soft limit, 120 hard limit
Imports: stdlib → third-party → local, separated by blank lines
```

#### Naming Conventions
| Entity | Convention | Example |
|---|---|---|
| Module | `snake_case` | `stt_service.py` |
| Class | `PascalCase` | `STTService` |
| Function/Method | `snake_case` | `transcribe_audio()` |
| Constant | `UPPER_SNAKE` | `MAX_SPEECH_BUFFER_CHUNKS` |
| Private | `_leading_underscore` | `_load_model()` |
| Type alias | `PascalCase` | `AudioChunk = np.ndarray` |

#### Mandatory Patterns
```python
# LOGGING — not print()
import logging
logger = logging.getLogger(__name__)

# TYPE HINTS — always
def process_audio(chunk: np.ndarray, sample_rate: int = 16000) -> dict | None:
    """Process a single audio chunk through VAD.
    
    Args:
        chunk: Float32 PCM audio samples in [-1.0, 1.0].
        sample_rate: Sample rate in Hz.
        
    Returns:
        Speech event dict or None if no state transition.
        
    Raises:
        ValueError: If chunk is empty or wrong dtype.
    """

# GUARD CLAUSES — fail fast, don't nest
def transcribe(audio: np.ndarray) -> str:
    if audio.size == 0:
        raise ValueError("Cannot transcribe empty audio")
    if audio.dtype != np.float32:
        audio = audio.astype(np.float32)
    # ... actual logic at indent level 1, not 5

# CONTEXT MANAGERS — for resources
with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
    ...

# EXPLICIT CLEANUP — always
finally:
    if tmp_path and os.path.exists(tmp_path):
        os.remove(tmp_path)
```

#### Forbidden Patterns
```python
# ❌ Bare except
except:
    pass

# ❌ Mutable default arguments
def foo(items: list = []):  

# ❌ Star imports
from module import *

# ❌ Hardcoded absolute paths in logic (config.py is the ONE exception)
model_path = r"d:\Main\Project Polymath\..."

# ❌ Global mutable state without explicit documentation
some_list = []  # Modified by who? When? Why?

# ❌ print() in any non-script file
print("debug")

# ❌ Ignoring return values of write/send operations without logging
engine.write(data)  # Did it succeed? How many bytes?

# ❌ Magic numbers without named constants
if len(speech_buffer) > 500:  # What is 500? Why 500?
# ✅ Instead:
MAX_SPEECH_DURATION_CHUNKS = 500  # ~15s at 512 samples/chunk @ 16kHz
if len(speech_buffer) > MAX_SPEECH_DURATION_CHUNKS:
```

### 1.2 — Rust

```
Target: Stable toolchain (latest)
Formatter: rustfmt (default settings)
Linter: clippy (deny warnings in CI)
Unsafe: FORBIDDEN unless hardware abstraction requires it (document why)
```

#### Mandatory Patterns
```rust
// ERROR HANDLING — no unwrap() in library code
// ✅ Convert to PyResult for Python interop
fn start(&mut self) -> PyResult<()> {
    let device = host.default_output_device()
        .ok_or_else(|| PyRuntimeError::new_err("No output device"))?;
    // ...
}

// ❌ NEVER in library code (only allowed in tests/examples)
let device = host.default_output_device().unwrap();

// LOGGING — use println! with tags for now, migrate to `log` crate when appropriate
println!("[maya_audio] Speaker output stream started.");
```

### 1.3 — TypeScript/React

```
Target: TypeScript strict mode
Framework: React 19 + Vite 7
Styling: TailwindCSS 4
State: React hooks (useState, useRef, useEffect)
```

#### Mandatory Patterns
```typescript
// REFS for values used in callbacks/closures (no stale captures)
const statusRef = useRef('Ready');
useEffect(() => { statusRef.current = status; }, [status]);

// CLEANUP in useEffect
useEffect(() => {
    return () => { cleanupSession(); };
}, []);

// NULL CHECKS before DOM/API access
const inputChannel = inputs[0]?.[0];
if (!inputChannel) return true;

// TYPED event handlers
workletNode.port.onmessage = (event: MessageEvent<Float32Array>) => { ... };
```

---

## 2. ARCHITECTURE PRINCIPLES

### 2.1 — Service Abstraction Rule

Every external dependency (model, hardware, API) MUST be wrapped in a service class with:
1. A **Protocol** or abstract interface defining the contract
2. A **real implementation** that talks to the actual dependency
3. A **mock implementation** that works without the dependency
4. A **factory** or conditional import that selects between them

```python
# Pattern:
class STTService:
    """Wraps faster-whisper. Mock replaces this in tests."""
    def transcribe(self, audio: np.ndarray, sr: int) -> str: ...
    def unload(self) -> None: ...

class MockSTTService:
    """Returns canned transcription. No GPU needed."""
    def transcribe(self, audio: np.ndarray, sr: int) -> str:
        return "Hello, this is a test."
    def unload(self) -> None:
        pass
```

### 2.2 — Separation of Concerns

```
config.py         → ALL tuneable values (paths, rates, thresholds, ports)
main.py           → HTTP/WS routing + async orchestration ONLY
services/*.py     → Business logic wrappers around external tools
model/*.py        → AI model wrappers (VAD, future additions)
tests/*.py        → Test code ONLY — no production logic here
```

**main.py must NEVER**:
- Import torch, whisper, llama_cpp, or kokoro directly
- Contain model loading logic
- Contain audio processing math
- Contain hardcoded paths

### 2.3 — Configuration Hierarchy

```
Environment variable  →  .env file  →  config.py default
      (highest)           (middle)        (lowest)
```

All paths, model names, sample rates, ports must be configurable. Hardcoded values are bugs.

### 2.4 — Error Propagation

| Layer | Responsibility |
|---|---|
| Service | Catch library exceptions → log → raise domain-specific exception or return sentinel |
| main.py | Catch service exceptions → send WS error frame → log → continue serving |
| WebSocket | Never crash the server. A single bad client must not kill all sessions. |
| Rust | Return `PyResult<T>` for ALL public methods. Never `panic!()` in library code. |

---

## 3. ML/DL ENGINEERING STANDARDS

### 3.1 — Model Loading

```python
# ✅ CORRECT: Lazy loading with explicit lifecycle
class STTService:
    def __init__(self):
        self._model = None  # Not loaded yet
    
    def _ensure_loaded(self):
        if self._model is None:
            self._model = WhisperModel("small", compute_type="int8")
    
    def unload(self):
        del self._model
        self._model = None
        torch.cuda.empty_cache()
        gc.collect()

# ❌ WRONG: Loading at import time
model = WhisperModel("small")  # Runs when module is imported!
```

### 3.2 — VRAM Management

**RULE: Document VRAM budget for every model operation.**

```python
# ✅ Always include VRAM annotation
def load_llm(self):
    """Load Qwen 2.5 7B Q4_K_M.
    
    VRAM: ~4.5 GB (all layers GPU, n_ctx=4096)
    Assumes STT model has been unloaded first.
    """
```

**Sequential loading protocol**:
1. Before loading model B, unload model A
2. Call `torch.cuda.empty_cache()` and `gc.collect()` after unloading
3. Verify with `torch.cuda.memory_allocated()` that VRAM is actually freed
4. Log VRAM state at each transition

### 3.3 — Audio Engineering

**Sample Rate Chain — DOCUMENT AND ENFORCE**:
```
Browser AudioContext: 16,000 Hz (configured in getUserMedia)
faster-whisper input: 16,000 Hz (native, no conversion needed)
Kokoro TTS output:    24,000 Hz (model native rate)
Rust resampler:       24,000 → device_rate Hz (usually 48,000)
cpal speaker output:  device_rate Hz (queried from hardware)
```

**NEVER assume sample rates match. ALWAYS resample explicitly.**

**Audio buffer math — always show your work**:
```
512 samples @ 16kHz = 32ms per chunk
500 chunks × 32ms = 16,000ms = 16 seconds (OOM guard threshold)
HeapRb capacity: 480,000 samples @ 48kHz = 10 seconds of buffered playback
```

### 3.4 — Tensor/Array Discipline

```python
# ✅ Always specify dtype explicitly
audio = np.zeros(512, dtype=np.float32)

# ✅ Always copy when receiving from external buffers
chunk = np.frombuffer(message["bytes"], dtype=np.float32).copy()

# ✅ Always validate dtype before passing to models
assert audio.dtype == np.float32, f"Expected float32, got {audio.dtype}"

# ✅ Always normalise audio to [-1.0, 1.0] range
if audio.dtype == np.int16:
    audio = audio.astype(np.float32) / 32768.0

# ❌ Never pass int16 to a model expecting float32 — silent data corruption
```

### 3.5 — System Prompt Engineering

For LLM-based personas, the system prompt is **production code**, not a suggestion.

```python
THERAPIST_SYSTEM_PROMPT = """You are Maya, a warm and empathetic conversational companion in your mid-twenties. 
You speak naturally, like a real person — using filler words ("I see...", "Hmm", "You know what..."), 
asking thoughtful follow-up questions, and responding with genuine warmth.

VOICE RULES (critical — your text will be spoken aloud by a TTS engine):
- Write in spoken English, not written English. Use contractions (don't, I'm, you're).
- Keep responses to 1-3 sentences unless the user asks for detail.
- Never use bullet points, numbered lists, markdown, or special formatting.
- Never use emojis, asterisks for actions, or parenthetical stage directions.
- Use natural pauses: "..." for thoughtful pauses, "—" for interrupting yourself.
- Sound human. Say "hmm" and "yeah" and "I mean" where natural.

THERAPEUTIC APPROACH:
- Active listening — reflect back what the user said before responding.
- Validate emotions before offering perspective.
- Ask open-ended questions.
- Never diagnose, prescribe, or claim to be a licensed therapist.
- If someone expresses crisis/self-harm, provide crisis helpline numbers immediately.
"""

# RULES FOR SYSTEM PROMPTS:
# 1. Keep under 500 tokens (every token reduces context for conversation)
# 2. TTS-specific rules are NON-NEGOTIABLE (no markdown → garbled speech)
# 3. Version-control the prompt. Changes = PR + review.
# 4. Test with 10+ diverse inputs before shipping changes.
```

---

## 4. TESTING STANDARDS

### 4.1 — Test Taxonomy

| Type | Scope | Requires Hardware? | When to Run |
|---|---|---|---|
| **Unit** | Single function/class, all deps mocked | No GPU, no Rust, no mic | Every change |
| **Integration** | Service + FastAPI test client | No GPU (mocked models) | Every change |
| **E2E** | Full pipeline, real models | GPU + mic + speaker | Before release |

### 4.2 — Mandatory Test Coverage

Every new service class MUST have tests for:
1. **Happy path** — correct input produces correct output
2. **Empty/null input** — graceful handling, no crash
3. **Model not loaded** — returns sentinel or raises cleanly
4. **Concurrent access** — thread safety under contention

### 4.3 — Test Isolation Rules

```python
# ✅ Mock heavy dependencies BEFORE importing modules that use them
def _inject_mock_torch():
    if 'torch' not in sys.modules:
        sys.modules['torch'] = MagicMock()

# ✅ Use fixtures, not module-scope setup
@pytest.fixture()
def mock_stt():
    svc = MockSTTService()
    yield svc

# ❌ Never let tests touch real GPU/mic/speaker
# ❌ Never let test outcomes depend on network access
# ❌ Never let one test's state leak into another
```

### 4.4 — Test Naming Convention

```python
class TestSTTService:
    def test_transcribe_returns_text_for_valid_audio(self):     # happy path
    def test_transcribe_raises_on_empty_audio(self):            # edge case
    def test_transcribe_handles_model_not_loaded(self):         # error state
    def test_unload_frees_gpu_memory(self):                     # lifecycle
```

---

## 5. PERFORMANCE STANDARDS

### 5.1 — Latency Budgets

For a real-time voice conversation, total response time must feel natural:

| Stage | Budget | Notes |
|---|---|---|
| VAD detection | ~100ms | Silero is fast |
| STT transcription | ~1s for 5s of speech | faster-whisper small, INT8 |
| LLM first token | ~200ms | Qwen 7B Q4, full GPU |
| LLM generation | ~80-100 tok/s | ~2-3s for a 2-sentence response |
| TTS first audio | ~300ms | Kokoro CPU, first sentence |
| **Total time-to-first-audio** | **~2s** | User speaks → hears start of reply |

### 5.2 — Memory Discipline

- Python objects holding large arrays (audio buffers, model weights) must implement explicit `cleanup()` / `unload()` methods
- Use `del` + `gc.collect()` + `torch.cuda.empty_cache()` when freeing GPU models
- Speech buffers must have hard size caps (OOM guard)
- Ring buffer sizes must be documented with time-duration math

### 5.3 — Streaming Over Batching

**Always prefer streaming over batching** for user-facing latency:
- LLM: stream tokens, chunk into sentences, TTS each sentence immediately
- TTS: synthesize per-sentence, don't wait for full response
- Audio: write chunks to ring buffer as they arrive, don't accumulate

---

## 6. ERROR HANDLING & RESILIENCE

### 6.1 — The Three Rules

1. **Log everything** — level, timestamp, module, message, traceback
2. **Degrade gracefully** — if TTS fails, still send text transcript; if STT fails, send error message
3. **Never crash the server** — a single client's bad audio must not kill other sessions

### 6.2 — Exception Hierarchy

```python
# Define domain exceptions in a dedicated module
class MayaError(Exception):
    """Base exception for Maya Core."""

class ModelNotLoadedError(MayaError):
    """Raised when inference is requested but model is not ready."""

class AudioPipelineError(MayaError):
    """Raised when audio processing fails."""

class VRAMExhaustedError(MayaError):
    """Raised when GPU memory is insufficient for requested operation."""
```

### 6.3 — WebSocket Error Protocol

```python
try:
    result = await dangerous_operation()
except ModelNotLoadedError:
    await send_json(ws, {"type": "status", "msg": "Model loading, please wait..."})
except VRAMExhaustedError:
    await send_json(ws, {"type": "error", "msg": "GPU memory full. Try again shortly."})
    logger.error("VRAM exhausted during inference", exc_info=True)
except Exception as exc:
    await send_json(ws, {"type": "error", "msg": "Something went wrong."})
    logger.exception("Unexpected error in WS session")
    # DO NOT re-raise — keep the WS alive for recovery
```

---

## 7. GIT STANDARDS

### 7.1 — Commit Convention

```
<type>(<scope>): <description>

Types: feat, fix, refactor, test, docs, chore, perf
Scopes: core, audio, ui, config, infra

Examples:
  feat(core): add STT service with faster-whisper
  fix(audio): resample 24kHz→48kHz in Rust engine
  test(core): add LLM service unit tests
  chore(infra): update .gitignore, add __init__.py files
  refactor(core): replace Mini-Omni2 with pipeline architecture
```

### 7.2 — What NEVER Gets Committed

```gitignore
# Model weights (too large for git)
*.pth
*.pt
*.gguf
*.onnx
*.bin
checkpoint/

# Build artifacts
target/
dist/
*.whl
*.egg-info/

# Environment
.venv/
.env
node_modules/

# Logs
*.log
build*.log
maturin_log*.txt
pytest_out.txt

# OS
.DS_Store
Thumbs.db
```

---

## 8. DEPENDENCY MANAGEMENT

### 8.1 — Python Dependencies

- Pin MAJOR.MINOR for ML libraries (torch, transformers) — patch versions can break CUDA
- Use `>=` for utility libraries (numpy, fastapi) — these are stable
- Always specify CUDA index URL for torch
- Document WHY each dependency exists with inline comments

### 8.2 — Rust Dependencies

- Pin MAJOR.MINOR in Cargo.toml
- Use `cargo update` deliberately, not automatically
- Each new crate must be justified in a comment

### 8.3 — System Dependencies

Document these in README:
- NVIDIA driver version
- CUDA toolkit version (must match torch)
- eSpeak-NG (Kokoro TTS dependency)
- Rust toolchain version
- Node.js version

---

## 9. DOCUMENTATION STANDARDS

### 9.1 — README Must Include

1. One-sentence project description
2. Architecture diagram (Mermaid)
3. Prerequisites (exact versions) 
4. Setup steps (copy-pasteable commands)
5. How to run (single command)
6. How to test (single command)

### 9.2 — Code Comments

```python
# ✅ WHY comments — explain non-obvious decisions
# Pitch shift is +3.5 semitones: shifts neutral TTS into younger female range
shifted = librosa.effects.pitch_shift(y=chunk, sr=24000, n_steps=3.5)

# ✅ ARCHITECTURE comments — explain system boundaries
# Audio INPUT comes from the browser via WebSocket, NOT the server's microphone.
# This makes the application deployable to cloud infrastructure.

# ❌ WHAT comments — don't restate the code 
# Increment counter by 1
counter += 1
```

---

## 10. PROJECT MAYA — SPECIFIC CONTEXT

### 10.1 — Architecture Summary

```
Browser mic (16kHz) → WebSocket → FastAPI → VAD (Silero 6.3, 300 ms silence)
  → End-of-turn gate (Smart Turn v3.2, CPU; hold ≤ 2 s on "pause")
  → STT (faster-whisper small, CPU int8) → LLM (Qwen 2.5 7B, GPU)
  → TTS (Kokoro-82M, CPU) → Rust AudioEngine (resample + paced play,
    follows the Windows default output device) → Speaker
```

### 10.2 — Hardware Constraints

```
GPU: NVIDIA RTX 4050, 6 GB VRAM
Peak VRAM budget: 4.5 GB (leave 1.5 GB headroom for CUDA overhead)
CPU: Available for Kokoro TTS (82M params, runs on CPU)
OS: Windows 11
Python: 3.10+ (.venv is 3.12; system Python may differ)
```

### 10.3 — Key Files

| File | Purpose | Hot path? |
|---|---|---|
| `maya_core/src/main.py` | WebSocket server + pipeline orchestration | YES |
| `maya_core/src/config.py` | All tuneable parameters | NO |
| `maya_core/src/model/vad.py` | Silero VAD wrapper | YES |
| `maya_core/src/services/stt_service.py` | faster-whisper wrapper | YES |
| `maya_core/src/services/llm_service.py` | Qwen 2.5 wrapper | YES |
| `maya_core/src/services/tts_service.py` | Kokoro wrapper | YES |
| `maya_core/src/services/audio_service.py` | Rust engine Python wrapper | YES |
| `maya_core/src/services/turn_service.py` | Smart Turn ONNX wrapper (pause vs done) | YES |
| `maya_core/src/services/echo_service.py` | Echo reference, WebRTC AEC3, spoken-text overlap | YES |
| `maya_core/src/turn_gate.py` | Holds a finished VAD segment until end of turn is decided | YES |
| `maya_core/src/timing.py` | Per-turn latency/VRAM records → `logs/turns.jsonl` | YES |
| `maya_core/src/recording.py` | Opt-in mic recording (`MAYA_RECORD_INPUT=1`) | NO |
| `maya_core/scripts/vad_harness.py` | VAD threshold sweep on recordings; `--write` sets `.env` | NO |
| `maya_core/scripts/summarize_turns.py` | Summarises `logs/turns.jsonl` | NO |
| `maya_core/scripts/download_model.py` | Fetches LLM, Kokoro, Smart Turn (Smart Turn SHA-256 checked) | NO |
| `maya_audio/src/lib.rs` | Rust audio engine (resample + play) | YES |
| `maya_ui/src/App.tsx` | React frontend | NO (deferred) |

### 10.4 — Active Decisions Log

| Date | Decision | Rationale |
|---|---|---|
| 2026-03-30 | Replace Mini-Omni2 with STT+LLM+TTS pipeline | Mini-Omni2 is robotic, no voice control, no persona |
| 2026-03-30 | Use Kokoro-82M for TTS (not Orpheus) | Orpheus needs ~15GB VRAM; Kokoro runs on CPU with great quality |
| 2026-03-30 | Use Qwen 2.5 7B (not 3B) | 7B maintains therapeutic persona consistency; 3B loses character |
| 2026-03-30 | Sequential GPU loading (STT ↔ LLM) | Avoids VRAM contention; both get full GPU when active |
| 2026-03-30 | Resampling in Rust (rubato), not Python | Lower latency, runs in audio thread, zero Python GIL contention |
| 2026-03-30 | Keep TailwindCSS 4 for UI | User preference; UI work deferred |
| 2026-04-04 | Move conversation history out of LLMService into per-WS-session state | LLMService was a shared singleton — two clients would clobber each other's history |
| 2026-04-04 | Interrupt via threading.Event + asyncio.Task cancellation | Sets interrupt_event → _stream_and_play exits after current sentence; stale queued tasks cancelled so only last utterance wins |
| 2026-04-04 | MIN_TTS_CHARS=20 in generate_stream | Prevents single-word TTS calls (e.g. "Hmm.") that produce audible gaps; fragments merged until ≥20 chars |
| 2026-04-04 | LLM pre-warm not implemented — VRAM constraint | STT(500MB)+LLM(4.83GB) leaves only ~670MB headroom at startup; unsafe to pre-load both. LLM stays warm on turns 2+ naturally |
| 2026-04-04 | Interrupt visual: local orb snap before backend confirms | volume>0.18 while Speaking → orbState='listening' immediately; no WS round-trip needed for visual feedback |
| 2026-04-04 | Word reveal: staggered CSS animation-delay per word span | Pure CSS, no timers; existing messages don't re-animate because React keys on stable message id (not array index) |
| 2026-04-04 | End-of-response chime: new AudioContext per chime, closed after playback | Avoids managing suspended context state; 528Hz sine, 0.65s decay, amplitude 0.06 (unobtrusive) |
| 2026-04-04 | PTT mode: refs not state for worklet callback | pttHeldRef/isPTTModeRef prevent stale closure capture in onmessage handler; mirror state drives UI |
| 2026-04-05 | Voice persona: voice param on synthesize(), not per-session TTSService | All Kokoro voices are in voices-v1.0.bin; no model reload needed; voice= kwarg threads choice through without new service instance |
| 2026-04-05 | Voice captured at speech-end time, not stream-time | session_voice passed by value into _handle_speech_end task; mid-utterance changes deferred to next turn — prevents partial-voice TTS output |
| 2026-04-05 | Mood detection: client-side keyword matching, not LLM inference | Avoids extra GPU inference cost; good enough for ambient UX; classifies on last 3 user messages to weight recency |
| 2026-04-05 | Session recap: computed before messages cleared in toggleSession | exchangeCount + durationMs captured from live state before setMessages([]) fires; shown as card above transcript area |
| 2026-12-19 | STT unloaded per turn only when it may be on the GPU (MAYA_STT_UNLOAD_EACH_TURN=auto/always/never) | Unloading a CPU STT frees no VRAM and forces a reload every turn; always/never kept for A/B latency tests |
| 2026-12-21 | Audio output follows the Windows default device by polling (MAYA_AUDIO_DEVICE_POLL_S=1.0) | cpal has no device-change event; a ~2 ms check per second on the audio thread reopens the stream on the new default and drops audio buffered at the old device's rate |
| 2026-12-21 | Paced writes into the 10 s ring buffer (wait for free_frames, ~1 s pieces) | Long replies overflowed it and push_slice dropped 60 s of speech in one session (skipped words); barge-in now also clears queued playback |
| 2026-12-21 | VAD end-of-speech silence 500 ms (MAYA_VAD_SILENCE_MS); merge a turn into the next if Maya has not spoken | Silero default 100 ms split messages at every breath; cancelled halves were lost. +400 ms per turn latency |
| 2026-12-21 | Silero VAD pinned to pip silero-vad==6.3 (was unpinned torch.hub master, 6.2.1); .env is now actually loaded | 6.3: fewer false positives, better short-pause handling; hub master could change under us. Real env vars win over .env |
| 2026-12-21 | VAD threshold is tuned per user with scripts/vad_harness.py on opt-in recordings (MAYA_RECORD_INPUT=1) | Threshold depends on mic + room; harness replays real Silero on recorded audio vs Whisper word times (trimmed to above-noise-floor frames) and writes MAYA_VAD_THRESHOLD to .env |
| 2026-12-21 | Smart Turn v3.2 (CPU ONNX) decides end of turn after 300 ms VAD silence; hold up to MAYA_TURN_MAX_PAUSE_MS=2000 total | Silence cannot tell a thinking pause from a finished turn. ~20-90 ms CPU, 0 VRAM. Features via faster-whisper FeatureExtractor (matches HF to 1e-6) — no transformers dependency. Fails open to silence-only |
| 2026-12-21 | System prompt carries today's date + part of day; persona rewritten for flowing conversation; style reminder sent after the latest user message | Model said it was 2023. Date/part of day only, so the prompt (llama.cpp cached prefix) changes a few times a day, not every minute. Qwen 7B ignored list/opener rules in the long prompt; a short reminder at the end fixed it (12-input check) |
| 2026-12-21 | n_ctx 2048→4096, max_tokens 200→400, history trimmed by character budget in batches (was last 10 exchanges), repeat_penalty 1.1 | 10 exchanges felt cut short. KV 56 KB/token: +112 MB; measured peak 5.2–5.7 GB of 6.1 GB. Batch trimming keeps the cached prefix valid between trims |
| 2026-12-21 | End-of-turn hold counts wall-clock time too and is polled on a 50 ms timer; mic chunk gaps (>0.3 s) and event-loop stalls are logged | Session cfaa0397: holds meant to last ≤2 s took 12–26 s because mic chunks arrived ~2/s and the gate only advanced per chunk. Cause (browser vs server) unknown; gap/lag logs will tell |
| 2026-12-21 | Echo guards: WebRTC AEC3 (livekit APM, CPU) on the mic with Maya's playback as reference; barge-in needs 400 ms of speech while she plays; transcripts made of her own recent words are dropped | Session cfaa0397 on laptop speakers: Maya cut herself off 0.2–1 s into 3 replies in a row. Browser AEC cannot see audio the Rust engine plays. Offline: 29–36 dB echo reduction with unknown delay; 0.64 ms per 32 ms chunk |
| 2026-12-21 | Barge-in verified by Whisper (MAYA_BARGE_IN_VERIFY=1): stop Maya only for real words that are not hers; mic sends silence while muted; hang-up stops playback | Session bb042d25: echo still cut off 10/19 replies in the real room (AEC3 fine offline); all transcribed as nothing or her own words. Costs ~1.5–2 s of barge-in latency. Muting stopped the stream, so turns could not end until unmute + a sound |

---

## 11. POST-TASK VERIFICATION CHECKLIST

**Run this EVERY TIME before declaring a task complete.**

### 11.1 — Code Correctness

- [ ] All modified files saved and syntactically valid
- [ ] No `import X` where X doesn't exist in the project or installed packages
- [ ] No references to functions/classes/methods that don't exist
- [ ] All file paths are correct for Windows (backslashes in filesystem ops)
- [ ] No hardcoded absolute paths outside of config.py
- [ ] All new functions have type hints and docstrings
- [ ] No `print()` statements (use `logger`)
- [ ] No bare `except:` blocks
- [ ] No mutable default arguments

### 11.2 — Tests

- [ ] Existing tests still pass (`pytest maya_core/tests/ -v`)
- [ ] New code has corresponding test file
- [ ] Tests work WITHOUT GPU, Rust build, or network (all mocked)
- [ ] No test depends on another test's side effects

### 11.3 — Integration

- [ ] New services follow the Service Abstraction Rule (Section 2.1)
- [ ] Config values are in config.py, not hardcoded in service files
- [ ] Error cases send WS error/status frames to the frontend
- [ ] VRAM budget is documented for any model loading operation

### 11.4 — Self-Audit Questions

Ask yourself:
1. "If I close this conversation and reopen it, will the code make sense?" → If no, add comments.
2. "If this function receives unexpected input, will it crash or degrade?" → If crash, add guards.
3. "Did I verify that function/API actually exists, or did I assume?" → If assumed, verify NOW.
4. "Is there a simpler way to do this?" → If yes, refactor.
5. "Did I introduce any state that isn't cleaned up?" → If yes, add cleanup.

### 11.5 — Context Continuity

After completing a task, update:
- [ ] `Claude.md` Section 10.4 (Active Decisions Log) if any decisions were made
- [ ] `task.md` artifact with completed items marked `[x]`
- [ ] Implementation plan if scope changed

---

## 12. ITERATIVE LEARNING — MISTAKE LOG

> When a mistake is detected (by self or user), document it here to prevent recurrence.
> Format: Date | Mistake | Root Cause | Prevention Rule

| Date | Mistake | Root Cause | Prevention Rule |
|---|---|---|---|
| — | (Template row) | — | — |

**Rules derived from mistakes get promoted to the relevant section above.**

---

*Last updated: 2026-12-21*
*Maintained by: Claude (Antigravity) in collaboration with the project owner.*
