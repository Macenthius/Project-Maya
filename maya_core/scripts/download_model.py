"""
download_model.py — One-shot setup script to download all required models.

Downloads:
  1. Qwen 2.5 7B Instruct (Q4_K_M GGUF) — LLM backbone
  2. Kokoro v1.0 ONNX model files         — TTS engine (manual download links)
  3. Smart Turn v3.2 (CPU ONNX, 8.7 MB)    — end-of-turn detection (pause vs done)
  4. faster-whisper 'small' model         — auto-downloaded by library on first use

Run once before starting Maya:
  python maya_core/scripts/download_model.py

VRAM budget after all models loaded (sequential):
  STT:  ~500 MB (GPU, int8_float16)
  LLM:  ~4.5 GB (GPU, Q4_K_M all layers)
  TTS:  ~300 MB (CPU RAM, 0 VRAM)
  TOTAL GPU PEAK: ~4.5 GB (well within RTX 4050 6GB)
"""

import argparse
import os
import sys
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths — must match config.py defaults
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent.parent.parent  # Project root
# Same rule as maya_core/src/config.py: <repo>/models unless MAYA_MODELS_DIR is set,
# so the server always looks where this script saved.
MODELS_DIR = Path(os.environ.get("MAYA_MODELS_DIR", str(BASE_DIR / "models")))

# Qwen 2.5 7B Q4_K_M — ~4.5 GB download
QWEN_GGUF_URL = (
    "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/"
    "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
)
QWEN_GGUF_FILENAME = "qwen2.5-7b-instruct-q4_k_m.gguf"

# Kokoro v1.0 ONNX — ~300 MB total
KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/kokoro-v1.0.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/voices-v1.0.bin"
)
KOKORO_MODEL_FILENAME = "kokoro-v1.0.onnx"
KOKORO_VOICES_FILENAME = "voices-v1.0.bin"


# Smart Turn v3.2 CPU — 8.7 MB, BSD-2-Clause (https://github.com/pipecat-ai/smart-turn)
SMART_TURN_URL = (
    "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx"
)
SMART_TURN_FILENAME = "smart-turn-v3.2-cpu.onnx"  # must match TURN_MODEL_FILENAME in config.py
# SHA-256 of the file as downloaded on 2026-12-21; a mismatch means upstream changed it.
SMART_TURN_SHA256 = "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"


def _sha256(path: Path) -> str:
    """Hex SHA-256 of a file, read in 1 MB blocks."""
    import hashlib  # noqa: PLC0415
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _progress_hook(block_num: int, block_size: int, total_size: int) -> None:
    """Simple progress hook for urllib.request.urlretrieve."""
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(downloaded / total_size * 100, 100)
        mb_done = downloaded / 1_048_576
        mb_total = total_size / 1_048_576
        print(f"\r  {pct:.1f}% — {mb_done:.1f} / {mb_total:.1f} MB", end="", flush=True)
    else:
        mb_done = downloaded / 1_048_576
        print(f"\r  {mb_done:.1f} MB downloaded...", end="", flush=True)


def _download(url: str, dest: Path, label: str) -> None:
    """Download a file with a progress bar."""
    if dest.exists():
        size_mb = dest.stat().st_size / 1_048_576
        print(f"  ✓ {label} already exists ({size_mb:.0f} MB). Skipping.")
        return

    print(f"\n  ↓ Downloading {label}...")
    print(f"    URL: {url}")
    print(f"    → {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)

    try:
        urllib.request.urlretrieve(url, str(dest), reporthook=_progress_hook)
        print()  # Newline after progress bar
        size_mb = dest.stat().st_size / 1_048_576
        print(f"  ✓ {label} downloaded ({size_mb:.0f} MB).")
    except Exception as exc:
        print(f"\n  ✗ Failed to download {label}: {exc}")
        if dest.exists():
            dest.unlink()  # Remove partial download
        raise


def _check_espeak() -> None:
    """Warn if eSpeak-NG is not installed (required by kokoro-onnx on some builds)."""
    import shutil
    if shutil.which("espeak-ng") or shutil.which("espeak"):
        print("  ✓ eSpeak-NG found in PATH.")
    else:
        print(
            "  ⚠ eSpeak-NG not found. Kokoro TTS may fail for some text inputs.\n"
            "    Install from: https://github.com/espeak-ng/espeak-ng/releases\n"
            "    On Windows: download the .msi installer."
        )


def _warmup_faster_whisper(model_size: str = "small") -> None:
    """Trigger faster-whisper's auto-download by instantiating the model briefly."""
    try:
        print(f"\n  Warming up faster-whisper '{model_size}' (auto-downloads if needed)...")
        from faster_whisper import WhisperModel  # noqa: PLC0415
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        del model
        print(f"  ✓ faster-whisper '{model_size}' ready.")
    except ImportError:
        print("  ✗ faster-whisper not installed. Run: pip install faster-whisper")
    except Exception as exc:
        print(f"  ⚠ faster-whisper warm-up failed (non-fatal): {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Maya model files")
    parser.add_argument("--skip-llm", action="store_true", help="Skip Qwen GGUF download (large)")
    parser.add_argument("--skip-tts", action="store_true", help="Skip Kokoro ONNX download")
    parser.add_argument("--skip-stt", action="store_true", help="Skip faster-whisper warmup")
    parser.add_argument("--skip-turn", action="store_true", help="Skip Smart Turn download")
    args = parser.parse_args()

    print("=" * 60)
    print("Maya Model Setup")
    print(f"Models directory: {MODELS_DIR}")
    print("=" * 60)

    if not args.skip_llm:
        print("\n[1/4] Qwen 2.5 7B Instruct (Q4_K_M GGUF) — ~4.5 GB VRAM when loaded")
        _download(QWEN_GGUF_URL, MODELS_DIR / QWEN_GGUF_FILENAME, "Qwen 2.5 7B Q4_K_M")
    else:
        print("\n[1/4] Skipping LLM download (--skip-llm).")

    if not args.skip_tts:
        print("\n[2/4] Kokoro v1.0 ONNX — ~300 MB RAM, 0 VRAM (CPU)")
        _download(KOKORO_MODEL_URL, MODELS_DIR / KOKORO_MODEL_FILENAME, "Kokoro ONNX model")
        _download(KOKORO_VOICES_URL, MODELS_DIR / KOKORO_VOICES_FILENAME, "Kokoro voices")
        _check_espeak()
    else:
        print("\n[2/4] Skipping TTS download (--skip-tts).")

    if not args.skip_turn:
        print("\n[3/4] Smart Turn v3.2 — end-of-turn detection, ~9 MB RAM, 0 VRAM (CPU)")
        dest = MODELS_DIR / SMART_TURN_FILENAME
        if not dest.is_file():
            _download(SMART_TURN_URL, dest, "Smart Turn v3.2")
        digest = _sha256(dest)
        if digest == SMART_TURN_SHA256:
            print("  ✓ Smart Turn checksum OK.")
        else:
            print(f"  ⚠ Smart Turn checksum differs ({digest}); upstream may have updated the file.")
    else:
        print("\n[3/4] Skipping Smart Turn download (--skip-turn).")

    if not args.skip_stt:
        print("\n[4/4] faster-whisper 'small' — ~500 MB VRAM (GPU)")
        _warmup_faster_whisper("small")
    else:
        print("\n[4/4] Skipping STT warmup (--skip-stt).")

    print("\n" + "=" * 60)
    print("Setup complete. Start Maya with:")
    print("  python maya_core/src/main.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
