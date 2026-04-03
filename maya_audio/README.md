# Maya Audio

Rust-powered audio engine for Maya. This crate is exposed as a PyO3 extension module to Python.

## Features
- Low-latency Audio I/O via CPAL
- High-quality Resampling via Rubato
- Lock-free Ring Buffers
- VAD Implementation (Planned: Silero-VAD via ONNX or WebRTC)

## Build Instructions

This is a PyO3 extension, designed to be built by `maturin`.

```bash
# From project root
maturin develop
```

Or for release build:
```bash
maturin develop --release
```
