/*
 * Copyright (c) 2026 [Divij Harshavardhan Kulkarni]. All rights reserved.
 *
 * This source file is original creative work authored for Project Maya.
 * It is protected under applicable copyright law (including the Indian
 * Copyright Act, 1957 and the Berne Convention). Reproduction, distribution,
 * or derivative use without explicit written permission is prohibited.
 *
 * Third-party libraries used (each under their own open-source licences):
 *   cpal     — Apache 2.0   — https://github.com/RustAudio/cpal
 *   rubato   — MIT          — https://github.com/HEnquist/rubato
 *   ringbuf  — MIT          — https://github.com/nickel-org/ringbuf
 *   PyO3     — Apache 2.0   — https://github.com/PyO3/pyo3
 *   numpy    — BSD-3-Clause — (via pyo3-numpy)
 *
 * Use of these libraries does NOT make this file a derivative of them.
 * The original copyrightable elements are the architectural patterns
 * and algorithms listed below — see [COPYRIGHT] markers throughout.
 *
 * ── lib.rs — Maya Audio Rust Extension (Output-Only, Phase 4A + 5 Resampling) ──
 *
 * Architecture:
 *   Python write_resampled(Vec<f32>, input_rate: u32)
 *     → rubato SincFixedIn resampler (24kHz → device_rate, usually 48kHz)
 *     → HeapRb producer
 *     → cpal output callback (high-priority audio thread)
 *     → speakers
 *
 * Sample rate chain:
 *   Kokoro TTS output: 24,000 Hz float32
 *   rubato target:     device_rate Hz (queried from cpal at stream open time)
 *   cpal stream:       device_rate Hz (hardware native)
 *
 * Zero-copy path: write_numpy() accepts a PyReadonlyArray1<f32> directly,
 *   reading from Python's numpy buffer without .tolist() conversion.
 *   Note: rubato still requires an owned Vec<f32> internally, so a single
 *   copy occurs at the Rust boundary (not multiple Python list allocations).
 *
 * Resampler state: cached inside AudioEngine after first call.
 *   Ratio is constant (always 24000 → device_rate), so we build it once.
 *
 * Interrupt / buffer-clear:
 *   clear_buffer() sets an Arc<AtomicBool> mute flag shared with the cpal
 *   callback. The callback drains remaining samples (popping but outputting
 *   silence) until the ring buffer is empty, then clears the flag. This
 *   ensures stale TTS audio stops playing immediately when the user interrupts.
 *
 * ── Original copyrightable elements (see [COPYRIGHT] markers below) ──
 *   [COPYRIGHT-1] PyO3 unsendable thread-isolation pattern
 *   [COPYRIGHT-2] Arc<AtomicBool> interrupt-drain algorithm (auto-clear on empty)
 *   [COPYRIGHT-3] Lazy-cached resampler with partial-chunk padding & trim
 *   [COPYRIGHT-4] Zero-copy numpy → Rust boundary via PyReadonlyArray1
 *   [COPYRIGHT-5] AudioEngine struct composition (fields + lifecycle design)
 */

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use numpy::PyReadonlyArray1;
use pyo3::prelude::*;
use ringbuf::{HeapProducer, HeapRb};
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};

// [COPYRIGHT-5] Original struct composition: the specific combination of
// HeapProducer, cpal::Stream, lazy SincFixedIn resampler, resampler_input_rate
// cache key, and Arc<AtomicBool> mute_flag within a single PyO3 unsendable class
// is an original architectural design authored for Project Maya.

/// AudioEngine — output-only audio device interface.
///
/// Manages a single output (speaker) stream backed by a lock-free ring buffer.
/// Python feeds audio via write_resampled() or write_numpy(); the cpal callback
/// drains the ring buffer to the speaker hardware in real time.
///
/// Interrupt support: clear_buffer() sets a mute flag. The cpal callback
/// drains the ring buffer silently until empty, then clears the flag automatically.
/// This prevents stale TTS audio from playing after the user interrupts Maya.
// [COPYRIGHT-1] The #[pyclass(unsendable)] designation combined with the
// queue-dispatch pattern (implemented in audio_service.py) is an original
// solution to the PyO3 thread-ownership constraint in an asyncio/ThreadPoolExecutor
// backend. No prior documented implementation of this pattern exists.
#[pyclass(unsendable)]
struct AudioEngine {
    output_producer: Option<HeapProducer<f32>>,
    output_stream: Option<cpal::Stream>,
    /// Device sample rate discovered at start(). Used for resampler ratio.
    device_sample_rate: u32,
    running: bool,
    /// Cached rubato resampler. Built lazily on first write_resampled() call.
    resampler: Option<SincFixedIn<f32>>,
    /// The input_rate the cached resampler was built for.
    resampler_input_rate: u32,
    /// Shared mute flag between Python (clear_buffer) and the cpal audio thread.
    /// When set: callback drains ring buffer silently, clears flag when empty.
    mute_flag: Arc<AtomicBool>,
    /// Latency measurement: reference point for the ns timestamps below.
    clock_origin: Instant,
    /// Latency measurement: ns since clock_origin at which the first non-muted
    /// sample after an empty buffer reached the device. 0 = not recorded since
    /// the last arm_audible(). Written by the cpal callback, read by Python.
    audible_ns: Arc<AtomicU64>,
    /// Device switching: name of the device the stream was opened on ("" =
    /// never started, or stopped on purpose — then no automatic reopen).
    device_name: String,
    /// Device switching: set by the cpal error callback (e.g. the device was
    /// unplugged), so refresh_output_device() reopens the stream.
    stream_failed: Arc<AtomicBool>,
}

#[pymethods]
impl AudioEngine {
    #[new]
    fn new() -> Self {
        AudioEngine {
            output_producer: None,
            output_stream: None,
            device_sample_rate: 48_000, // Safe default; overwritten by start()
            running: false,
            resampler: None,
            resampler_input_rate: 0,
            mute_flag: Arc::new(AtomicBool::new(false)),
            clock_origin: Instant::now(),
            audible_ns: Arc::new(AtomicU64::new(0)),
            device_name: String::new(),
            stream_failed: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Opens the default system speaker output stream.
    /// Queries the device's native sample rate and stores it for resampling.
    /// Idempotent — safe to call multiple times.
    fn start(&mut self) -> PyResult<()> {
        if self.running {
            return Ok(());
        }

        let host = cpal::default_host();

        let output_device = host
            .default_output_device()
            .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("No output device found"))?;

        let device_name = output_device
            .name()
            .unwrap_or_else(|_| "Unknown".to_string());
        println!("[maya_audio] Using output device: {}", device_name);
        self.device_name = device_name;
        self.stream_failed.store(false, Ordering::Release);

        let default_config = output_device.default_output_config().map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "Failed to get default output config: {}",
                e
            ))
        })?;

        let output_config: cpal::StreamConfig = default_config.clone().into();

        // Store device sample rate so Python can query it and resampler uses it
        self.device_sample_rate = output_config.sample_rate.0;
        println!(
            "[maya_audio] Device sample rate: {} Hz",
            self.device_sample_rate
        );

        // Ring buffer: 10 seconds at device rate.
        // Math: 48000 Hz × 10s = 480,000 samples
        let buffer_size = (self.device_sample_rate as usize) * 10;
        let (producer, mut consumer) = HeapRb::<f32>::new(buffer_size).split();
        self.output_producer = Some(producer);

        // A stream error (e.g. device unplugged) marks the stream as failed so
        // the next refresh_output_device() reopens it on the current default.
        let stream_failed_cb = Arc::clone(&self.stream_failed);
        let err_fn = move |err| {
            eprintln!("[maya_audio] Stream error: {}", err);
            stream_failed_cb.store(true, Ordering::Release);
        };
        let channels = output_config.channels as usize;

        // Clone the mute flag for use in the callback (the callback owns this clone).
        let mute_flag_cb = Arc::clone(&self.mute_flag);

        // Latency measurement state owned by the callback. `was_empty` starts
        // true so the very first sound after start() counts as an onset.
        let audible_cb = Arc::clone(&self.audible_ns);
        let clock_origin = self.clock_origin;
        let frame_ns = 1_000_000_000u64 / (self.device_sample_rate.max(1) as u64);
        let mut was_empty = true;

        // [COPYRIGHT-2] Original interrupt-drain algorithm:
        // The pattern of (a) setting a shared AtomicBool mute flag from Python,
        // (b) continuing to pop and discard samples in the cpal callback while muted,
        // and (c) automatically clearing the flag only when all_pops_empty is true
        // (i.e., the ring buffer has been fully drained) is an original algorithm
        // designed for Maya's interrupt protocol. It guarantees stale TTS audio
        // is silenced without blocking the audio thread or requiring a polling loop.
        let output_stream = output_device
            .build_output_stream(
                &output_config,
                move |data: &mut [f32], info: &cpal::OutputCallbackInfo| {
                    let muted = mute_flag_cb.load(Ordering::Acquire);
                    let mut all_pops_empty = true;

                    for (frame_idx, frame) in data.chunks_mut(channels).enumerate() {
                        // Mono→multi-channel: duplicate the same sample across all channels
                        let sample_value = match consumer.pop() {
                            Some(v) => {
                                all_pops_empty = false;
                                if muted {
                                    0.0
                                } else {
                                    if was_empty {
                                        was_empty = false;
                                        // Latency measurement: estimate when this frame
                                        // leaves the device = now + its offset in this
                                        // buffer + cpal's playback-vs-callback estimate
                                        // (may be 0 on some backends). Only the first
                                        // onset after arm_audible() is kept (CAS on 0).
                                        let ts = info.timestamp();
                                        let device_ns = ts
                                            .playback
                                            .duration_since(&ts.callback)
                                            .map_or(0, |d| d.as_nanos() as u64);
                                        let onset_ns = (clock_origin.elapsed().as_nanos() as u64)
                                            + (frame_idx as u64) * frame_ns
                                            + device_ns;
                                        let _ = audible_cb.compare_exchange(
                                            0,
                                            onset_ns.max(1),
                                            Ordering::AcqRel,
                                            Ordering::Relaxed,
                                        );
                                    }
                                    v
                                }
                            }
                            None => {
                                was_empty = true;
                                0.0
                            }
                        };
                        for sample in frame.iter_mut() {
                            *sample = sample_value;
                        }
                    }

                    // Auto-clear mute once the ring buffer is fully drained.
                    // all_pops_empty means every pop() returned None → no stale audio remains.
                    if muted && all_pops_empty {
                        mute_flag_cb.store(false, Ordering::Release);
                    }
                },
                err_fn,
                None,
            )
            .map_err(|e| {
                pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "Failed to build output stream: {}",
                    e
                ))
            })?;

        output_stream.play().map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "Failed to start output stream: {}",
                e
            ))
        })?;

        self.output_stream = Some(output_stream);
        self.running = true;

        println!(
            "[maya_audio] Speaker output stream started at {} Hz.",
            self.device_sample_rate
        );
        Ok(())
    }

    /// Write and resample audio from input_rate to device_rate.
    ///
    /// This is the primary write path from Python. Kokoro TTS outputs 24kHz;
    /// cpal expects device_rate (usually 48kHz). rubato SincFixedIn handles
    /// the conversion with high-quality sinc interpolation.
    ///
    /// Args:
    ///   data: float32 PCM samples at input_rate Hz.
    ///   input_rate: Source sample rate (e.g. 24000 for Kokoro output).
    ///
    /// Returns: number of output samples written to the ring buffer.
    fn write_resampled(&mut self, data: Vec<f32>, input_rate: u32) -> PyResult<usize> {
        if data.is_empty() {
            return Ok(0);
        }

        if self.output_producer.is_none() {
            return Ok(0); // Not started yet; silently discard
        }

        // If input rate matches device rate, skip resampling (rare but possible)
        if input_rate == self.device_sample_rate {
            let producer = self.output_producer.as_mut().unwrap();
            let written = producer.push_slice(&data);
            if written < data.len() {
                eprintln!(
                    "[maya_audio] WARNING: ring buffer full — {} sample(s) dropped (pass-through path).",
                    data.len() - written
                );
            }
            return Ok(written);
        }

        // Build or reuse the resampler
        self.ensure_resampler(input_rate)?;

        let producer = self.output_producer.as_mut().unwrap();
        let resampler = self.resampler.as_mut().unwrap();

        // rubato SincFixedIn requires chunked input of exactly chunk_size samples.
        // chunk_size is determined at resampler construction time.
        let chunk_size = resampler.input_frames_next();
        let mut output_samples = 0usize;

        // Process complete chunks
        let mut pos = 0;
        while pos + chunk_size <= data.len() {
            let chunk = data[pos..pos + chunk_size].to_vec();
            // rubato expects Vec<Vec<f32>> (one vec per channel)
            let input_frames = vec![chunk];

            match resampler.process(&input_frames, None) {
                Ok(output_frames) => {
                    // output_frames[0] = channel 0 output
                    let written = producer.push_slice(&output_frames[0]);
                    if written < output_frames[0].len() {
                        eprintln!(
                            "[maya_audio] WARNING: ring buffer full — {} sample(s) dropped (resampled path).",
                            output_frames[0].len() - written
                        );
                    }
                    output_samples += written;
                }
                Err(e) => {
                    eprintln!("[maya_audio] Resampler error: {}", e);
                }
            }
            pos += chunk_size;
        }

        // [COPYRIGHT-3] Original partial-chunk handling algorithm:
        // rubato's SincFixedIn requires exactly chunk_size input frames per call.
        // When the final segment is shorter, it is zero-padded to chunk_size,
        // processed, and then only the mathematically valid output samples
        // (ceil(remainder * ratio)) are pushed — discarding the silence-derived tail.
        // This prevents an audible silence artefact at the end of each TTS sentence.
        let remainder = &data[pos..];
        if !remainder.is_empty() {
            let mut padded = remainder.to_vec();
            padded.resize(chunk_size, 0.0f32);
            let input_frames = vec![padded];
            if let Ok(output_frames) = resampler.process(&input_frames, None) {
                // Only push the valid (non-padded) portion of output
                let valid_out = (remainder.len() as f64 * self.device_sample_rate as f64
                    / input_rate as f64)
                    .ceil() as usize;
                let valid_out = valid_out.min(output_frames[0].len());
                let written = producer.push_slice(&output_frames[0][..valid_out]);
                if written < valid_out {
                    eprintln!(
                        "[maya_audio] WARNING: ring buffer full — {} sample(s) dropped (remainder path).",
                        valid_out - written
                    );
                }
                output_samples += written;
            }
        }

        Ok(output_samples)
    }

    // [COPYRIGHT-4] Original zero-copy numpy integration:
    // Using PyReadonlyArray1<f32> to obtain a direct Rust slice view into the
    // numpy array's memory buffer (proven safe by the GIL token _py), avoiding
    // the .tolist() Python↔Rust copy that would produce N small heap allocations.
    // A single slice.to_vec() at the Rust boundary is the minimum required copy
    // for rubato's owned-input API. This design is specific to the Maya pipeline's
    // hot audio-write path.

    /// Write a numpy float32 array to the ring buffer with resampling.
    ///
    /// Avoids Python list conversion overhead: reads directly from the numpy
    /// array's memory buffer without .tolist(). A single Vec<f32> copy still
    /// occurs at the Rust boundary (required by rubato's chunked API).
    ///
    /// Args:
    ///   data: PyReadonlyArray1<f32> — numpy array at input_rate Hz.
    ///   input_rate: Source sample rate (e.g. 24000).
    fn write_numpy(
        &mut self,
        _py: Python<'_>,
        data: PyReadonlyArray1<f32>,
        input_rate: u32,
    ) -> PyResult<usize> {
        // Get a Rust slice view into the numpy array's memory (GIL proven by _py token)
        let slice = data.as_slice().map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "Cannot get contiguous slice from numpy array: {}",
                e
            ))
        })?;

        // Copy slice into Vec for rubato (one allocation vs N Python list objects)
        self.write_resampled(slice.to_vec(), input_rate)
    }

    /// Mute the output and drain the ring buffer silently.
    ///
    /// Sets the mute flag shared with the cpal audio callback. The callback
    /// will pop and discard all buffered samples (outputting silence) until
    /// the ring buffer is empty, then clear the flag automatically.
    ///
    /// Call this when the user interrupts Maya to prevent stale TTS audio
    /// from continuing to play after the pipeline has stopped generating.
    fn clear_buffer(&self) -> PyResult<()> {
        self.mute_flag.store(true, Ordering::Release);
        println!("[maya_audio] Buffer muted — draining stale audio on interrupt.");
        Ok(())
    }

    /// Write raw float32 samples directly (no resampling). For debugging only.
    /// Use write_resampled() in production to ensure correct sample rate.
    fn write(&mut self, data: Vec<f32>) -> PyResult<usize> {
        if let Some(producer) = &mut self.output_producer {
            let written = producer.push_slice(&data);
            if written < data.len() {
                eprintln!(
                    "[maya_audio] WARNING: ring buffer full — {} sample(s) dropped (raw write path).",
                    data.len() - written
                );
            }
            Ok(written)
        } else {
            Ok(0)
        }
    }

    /// Returns the device's native sample rate.
    /// Python can call this to verify resampling is configured correctly.
    fn device_sample_rate(&self) -> u32 {
        self.device_sample_rate
    }

    /// Latency measurement: forget the last audible onset so the next one is
    /// recorded. Call before writing the first chunk of a reply.
    fn arm_audible(&self) {
        self.audible_ns.store(0, Ordering::Release);
    }

    /// Latency measurement: ns (since the engine's clock origin) of the first
    /// audible sample after the last arm_audible(), or None if none yet.
    fn audible_ns(&self) -> Option<u64> {
        match self.audible_ns.load(Ordering::Acquire) {
            0 => None,
            ns => Some(ns),
        }
    }

    /// Latency measurement: ns elapsed since the engine's clock origin, now.
    /// Python pairs this with time.perf_counter() to convert audible_ns().
    fn audio_clock_ns(&self) -> u64 {
        self.clock_origin.elapsed().as_nanos() as u64
    }

    /// Stops the output stream and releases hardware resources.
    fn stop(&mut self) -> PyResult<()> {
        self.close_stream();
        // Stopped on purpose: refresh_output_device() must not reopen it.
        self.device_name.clear();
        println!("[maya_audio] Speaker output stream stopped.");
        Ok(())
    }

    /// Follow the system's default output device (headphones, speakers, ...).
    ///
    /// Call periodically from the owner thread. If the Windows default output
    /// device changed, or the current stream reported an error (device
    /// unplugged), the stream is closed and reopened on the current default.
    /// Audio still buffered for the old device is dropped: it was resampled for
    /// the old device's rate and would play at the wrong speed on the new one.
    ///
    /// Returns: true if the stream was reopened on a (possibly new) device.
    /// Raises: RuntimeError if reopening failed; the next call retries.
    fn refresh_output_device(&mut self) -> PyResult<bool> {
        if self.device_name.is_empty() {
            return Ok(false); // never started, or stopped on purpose
        }
        let current = match cpal::default_host()
            .default_output_device()
            .and_then(|d| d.name().ok())
        {
            Some(name) => name,
            None => return Ok(false), // no output device right now; keep trying
        };
        let failed = self.stream_failed.load(Ordering::Acquire);
        if self.running && !failed && current == self.device_name {
            return Ok(false);
        }

        println!(
            "[maya_audio] Output device change: '{}' -> '{}'{}. Reopening stream.",
            self.device_name,
            current,
            if failed { " (stream error)" } else { "" }
        );
        self.close_stream();
        // start() opens the current default device. If it fails, running stays
        // false and device_name keeps the old name, so the next call retries.
        self.start()?;
        Ok(true)
    }

    /// Free space in the ring buffer, in device-rate samples (0 if not started).
    ///
    /// Python waits for room before writing: pushing more than fits makes
    /// push_slice() drop the excess, which is heard as skipped words.
    fn free_frames(&self) -> usize {
        self.output_producer.as_ref().map_or(0, |p| p.free_len())
    }

    /// Name of the output device the stream is playing on ("" if not started).
    fn output_device_name(&self) -> String {
        self.device_name.clone()
    }
}

impl AudioEngine {
    /// Drop the stream, ring buffer and resampler. The resampler must go too:
    /// its ratio depends on the device rate, which may differ after a switch.
    fn close_stream(&mut self) {
        // Clear mute flag so the next stream starts in a clean state
        self.mute_flag.store(false, Ordering::Release);
        self.output_stream = None;
        self.output_producer = None;
        self.resampler = None;
        self.running = false;
    }

    /// Ensure the cached SincFixedIn resampler is built for the given input_rate.
    ///
    /// Resampler is rebuilt if input_rate changes (should not happen in practice —
    /// Kokoro always outputs 24kHz).
    ///
    /// Quality parameters chosen for real-time voice streaming:
    ///   sinc_len=64 / oversampling_factor=128 — excellent quality for speech at
    ///   ~75% less compute than sinc_len=256. The difference is inaudible on voice.
    ///   max_resample_ratio_relative=1.05 — minimal flexibility; ratio is fixed
    ///   (24kHz → device_rate) so a large range wastes memory.
    fn ensure_resampler(&mut self, input_rate: u32) -> PyResult<()> {
        if self.resampler.is_none() || self.resampler_input_rate != input_rate {
            let ratio = self.device_sample_rate as f64 / input_rate as f64;

            // sinc_len=64, oversampling_factor=128: real-time-optimised for voice.
            // Provides excellent quality at ~75% less compute than sinc_len=256.
            let params = SincInterpolationParameters {
                sinc_len: 64,
                f_cutoff: 0.95,
                interpolation: SincInterpolationType::Cubic,
                oversampling_factor: 128,
                window: WindowFunction::BlackmanHarris2,
            };

            // chunk_size=1024: processes 1024 input samples per call (~42ms at 24kHz)
            // max_resample_ratio_relative=1.05: minimal range, ratio is fixed
            let resampler = SincFixedIn::<f32>::new(
                ratio,
                1.05, // max_resample_ratio_relative — tight bound for fixed 24kHz→device_rate
                params, 1024, // chunk_size — input frames per process() call
                1,    // channels (mono)
            )
            .map_err(|e| {
                pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "Failed to build resampler ({} → {} Hz): {}",
                    input_rate, self.device_sample_rate, e
                ))
            })?;

            println!(
                "[maya_audio] Resampler built: {} Hz → {} Hz (ratio={:.4})",
                input_rate, self.device_sample_rate, ratio
            );

            self.resampler = Some(resampler);
            self.resampler_input_rate = input_rate;
        }
        Ok(())
    }
}

/// Python module entry point.
#[pymodule]
fn maya_audio(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<AudioEngine>()?;
    Ok(())
}
