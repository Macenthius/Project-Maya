# Project Maya

Maya is a local voice assistant: you talk, it listens, thinks and talks back. All of it runs on one consumer laptop (built and tested on an NVIDIA RTX 4050 with 6 GB of VRAM), with no cloud calls.

## How it works

```mermaid
flowchart LR
    Mic["Browser mic<br/>16 kHz"] -->|WebSocket| VAD["Silero VAD 6.3<br/>speech start/end"]
    VAD --> Turn["Smart Turn v3.2<br/>pause or done?"]
    Turn -->|done| STT["faster-whisper small<br/>CPU int8"]
    Turn -->|pause| VAD
    STT --> LLM["Qwen2.5-7B Q4_K_M<br/>llama.cpp, GPU"]
    LLM -->|sentence by sentence| TTS["Kokoro-82M ONNX<br/>CPU, 24 kHz"]
    TTS --> Rust["Rust audio engine<br/>resample + play"]
    Rust --> Spk["Default output device<br/>(follows headphones/speakers)"]
```

- **maya_core** (Python, FastAPI): the WebSocket server and the voice pipeline.
- **maya_audio** (Rust, pyo3 + cpal + rubato): resamples 24 kHz speech to the device rate and plays it. It follows the Windows default output device, so switching between headphones and speakers needs no restart.
- **maya_ui** (React 19, Vite 7, Tailwind 4): captures the microphone and shows the conversation.

Only the LLM uses the GPU (about 4.8 GB). Speech recognition, end-of-turn detection, echo cancellation and speech synthesis run on the CPU.

### Not hearing herself

On speakers the mic also picks up Maya's voice. The server knows exactly what it is playing, so it removes that from the mic stream with WebRTC's echo canceller (AEC3) before anything listens to it. While she is talking, a sound only stops her once it has lasted 0.4 s and Whisper has heard real words in it that are not her own; that check takes about 2 s on the CPU. Echo that gets past the canceller (no words, her own words, or a phrase Whisper invents from noise such as "Thank you.") never cuts her off. Hanging up stops her immediately.

### Turn taking

Silero VAD marks speech. After 300 ms of silence, Smart Turn looks at the end of what you said and decides whether you have finished or are only pausing. If you are pausing, Maya waits, and when you go on it becomes the same message. After 2 s of silence Maya answers anyway. If the Smart Turn model is missing, Maya falls back to ending a turn after 500 ms of silence.

The VAD threshold depends on your microphone and room. [docs/VAD_TUNING.md](docs/VAD_TUNING.md) explains how to record a session and tune it with `maya_core/scripts/vad_harness.py`.

## Response time

Measured with `maya_core/scripts/summarize_turns.py` over 81 logged turns (6 server runs, 19–24 Dec 2026) on an RTX 4050 Laptop GPU: speech-to-text on the CPU, Qwen2.5-7B Q4_K_M fully on the GPU. Time to first audio runs from when you stop talking to when you hear Maya.

| Stage | Warm p50 | Warm p90 |
|---|---|---|
| Speech-to-text | 1,589 ms | 2,648 ms |
| LLM first token | 341 ms | 558 ms |
| LLM first sentence | 724 ms | 1,007 ms |
| TTS first sentence | 812 ms | 1,778 ms |
| **Time to first audio** | **3,799 ms** | **5,898 ms** |

Warm = the LLM is already loaded (76 turns). The first turn after a start also loads the LLM (p50 4.6 s), so its time to first audio is 9.5 s at p50 and 11.6 s at p90 (5 turns). Peak GPU memory was 5,566 MiB of 6 GiB, including other programs on the GPU.

## Prerequisites

| Tool | Version |
|---|---|
| Windows | 10 or 11 |
| Python | 3.10+ (developed on 3.12) |
| NVIDIA GPU + driver | 6 GB VRAM or more, CUDA 12.1+ driver |
| Rust | latest stable (`rustup`) |
| Node.js | 18+ (LTS) |
| eSpeak-NG | on `PATH` (Kokoro needs it) |

## Setup

```bat
git clone <this repo>
cd Maya
setup.bat
```

`setup.bat` checks the prerequisites, creates `.venv`, installs the Python packages (with a CUDA build of `llama-cpp-python`), builds the Rust extension with `maturin develop --release`, and downloads the models into `models/` (about 5 GB). Its last step runs `git init` and commits; skip that step in a cloned repo.

To set up by hand instead:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r maya_core\requirements.txt
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121
cd maya_audio && maturin develop --release && cd ..
python maya_core\scripts\download_model.py
cd maya_ui && npm install && cd ..
```

## Run

```bat
start_maya.bat
```

This starts the backend on http://localhost:8000, waits for `/health`, then starts the UI on http://localhost:5173. Open the UI and start a session.

## Configure

Settings come from environment variables, then a `.env` file in the repo root, then the defaults in `maya_core/src/config.py`. The ones you are most likely to change:

| Variable | Default | What it does |
|---|---|---|
| `MAYA_VAD_THRESHOLD` | `0.4` | Silero speech threshold; tune it with the harness |
| `MAYA_TURN_DETECTOR` | `1` | `0` turns Smart Turn off (silence only) |
| `MAYA_TURN_THRESHOLD` | `0.5` | Lower it if Maya waits too long after questions; raise it if it still cuts in |
| `MAYA_TURN_MAX_PAUSE_MS` | `2000` | Longest silence before Maya answers anyway |
| `MAYA_VAD_SILENCE_MS` | 300 / 500 | Silence that ends speech (with / without Smart Turn) |
| `MAYA_ECHO_CANCEL` | `1` | Removes Maya's own voice from the mic (needs the `livekit` package) |
| `MAYA_BARGE_IN_MIN_MS` | `400` | How long you must talk over Maya before she checks whether to stop |
| `MAYA_BARGE_IN_VERIFY` | `1` | Stop only for real words that are not hers (`0`: duration alone, faster but echo can cut her off) |
| `MAYA_RECORD_INPUT` | `0` | `1` saves your mic input to `logs/recordings/` for tuning |
| `MAYA_STT_MODEL` / `MAYA_STT_DEVICE` | `small` / `cpu` | Whisper model and device |
| `MAYA_STT_NO_SPEECH_MAX` | `0.2` | Drop words Whisper rates as probably not speech (stops invented "Thank you."); raise it if real short replies go missing |
| `MAYA_LLM_CTX` | `4096` | LLM context: how much of the conversation Maya remembers |
| `MAYA_LLM_MAX_TOKENS` | `400` | Longest reply (casual replies stay short; this only stops long answers being cut off) |
| `MAYA_TTS_SPEED` | `0.95` | Speaking rate |
| `MAYA_TIMING` | `1` | Per-turn latency log in `logs/turns.jsonl` |

`logs/` is git-ignored. The timing log holds IDs, timestamps, lengths and counts, never what you said.

## Test

```bat
cd maya_core
..\.venv\Scripts\python.exe -m pytest tests -q
```

The tests mock torch, Whisper, the LLM and the audio engine, so they need no GPU, microphone or network.

## Docs

- [docs/VAD_TUNING.md](docs/VAD_TUNING.md): recording a session, tuning the VAD threshold, Smart Turn settings.
- [docs/MEASURING.md](docs/MEASURING.md): collecting and summarising per-turn latency and VRAM.
- [Claude.md](Claude.md): engineering standards and the decisions log.

## Models

| Model | Role | Source |
|---|---|---|
| Silero VAD 6.3 | Voice activity | [snakers4/silero-vad](https://github.com/snakers4/silero-vad) |
| Smart Turn v3.2 | End of turn | [pipecat-ai/smart-turn](https://github.com/pipecat-ai/smart-turn) |
| faster-whisper small | Speech to text | [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper) |
| Qwen2.5-7B-Instruct Q4_K_M | Language model | [bartowski GGUF](https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF) |
| Kokoro-82M v1.0 ONNX | Text to speech | [thewh1teagle/kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) |

Model weights are not in this repo; `download_model.py` fetches them.
