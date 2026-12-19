# Project Maya

**Project Maya** is a commercial-grade, voice-to-voice conversational AI application designed for local execution on consumer hardware (specifically optimized for NVIDIA RTX 4050 6GB).

## Architecture

Maya uses a hybrid architecture to combine the performance of Rust with the flexibility of Python:

- **Core Logic (Python)**: Orchestrates the AI models (LLM, TTS, STT/V2V), manages application state, and handles higher-level business logic.
- **Audio Engine (Rust)**: Handles low-latency audio input/output, voice activity detection (VAD), and DSP tasks.
- **Frontend (Web/React)**: A modern, responsive user interface communicating with the core via WebSocket.

## Prerequisites

- **Python 3.10+**
- **Rust (latest stable)**
- **Node.js 18+**
- **NVIDIA GPU** with CUDA support (6GB VRAM minimum)

## Usage

(Instructions will be added as the project evolves)
