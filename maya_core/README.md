# Maya Core

This is the Python-based AI orchestration layer for Project Maya.

## Responsibilities
- Model Inference (Mini-Omni2 / Moshi)
- Conversation State Management
- WebSocket Server (FastAPI)
- Audio Orchestration (via `maya_audio` extension)

## Setup

1. Create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # or .venv\Scripts\activate on Windows
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Build the Rust extension:
   ```bash
   maturin develop
   ```

## Usage
(To be added)
