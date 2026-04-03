/**
 * mic-processor.js — AudioWorkletProcessor for real-time mic capture.
 *
 * WHY an AudioWorklet and not MediaRecorder?
 * MediaRecorder produces compressed audio (opus/ogg) which is incompatible
 * with the raw float32 PCM that Silero VAD and Mini-Omni2 Whisper encoder expect.
 * AudioWorklet gives us direct access to the raw 32-bit float samples at the
 * exact sample rate the AudioContext was created with (we target 16kHz).
 *
 * Architecture:
 *   Browser mic → AudioContext (16kHz) → MicProcessor (worklet thread)
 *     → postMessage(Float32Array) → App.tsx main thread
 *       → WebSocket.send(binary ArrayBuffer) → FastAPI backend
 */
class MicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    // Accumulate samples until we have a full 512-sample frame.
    // 512 samples @ 16kHz = 32ms chunks — a good balance between
    // latency and per-message WebSocket overhead.
    this._buffer = new Float32Array(512);
    this._bufferWriteIndex = 0;
  }

  process(inputs) {
    // inputs[0] = first audio source, [0] = mono channel
    const inputChannel = inputs[0]?.[0];
    if (!inputChannel) return true; // Keep processor alive even if no input yet

    for (let i = 0; i < inputChannel.length; i++) {
      this._buffer[this._bufferWriteIndex++] = inputChannel[i];

      // When the accumulation buffer is full, post a copy to the main thread.
      // We MUST copy (slice) — postMessage with transfer would empty the buffer.
      if (this._bufferWriteIndex >= 512) {
        this.port.postMessage(this._buffer.slice(0));
        this._bufferWriteIndex = 0;
      }
    }

    // Returning true keeps the processor node alive.
    return true;
  }
}

registerProcessor('mic-processor', MicProcessor);
