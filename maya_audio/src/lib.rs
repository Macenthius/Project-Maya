/*
 * lib.rs — Maya Audio Rust Extension (Output-Only, Phase 4A + 5 Resampling)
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
 *
 * Resampler state: cached inside AudioEngine after first call.
 *   Ratio is constant (always 24000 → device_rate), so we build it once.
 */

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use numpy::PyReadonlyArray1;
use pyo3::prelude::*;
use ringbuf::{HeapProducer, HeapRb};
use rubato::{Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction};

/// AudioEngine — output-only audio device interface.
///
/// Manages a single output (speaker) stream backed by a lock-free ring buffer.
/// Python feeds audio via write_resampled() or write_numpy(); the cpal callback
/// drains the ring buffer to the speaker hardware in real time.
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

        println!(
            "[maya_audio] Using output device: {}",
            output_device.name().unwrap_or_else(|_| "Unknown".to_string())
        );

        let default_config = output_device
            .default_output_config()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!(
                "Failed to get default output config: {}", e
            )))?;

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

        let err_fn = |err| eprintln!("[maya_audio] Stream error: {}", err);
        let channels = output_config.channels as usize;

        // cpal callback: runs in high-priority audio thread.
        // Drains ring buffer on demand. Outputs silence (0.0) if buffer empty.
        let output_stream = output_device
            .build_output_stream(
                &output_config,
                move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                    for frame in data.chunks_mut(channels) {
                        // Mono→Stereo: duplicate the same sample across all channels
                        let value = consumer.pop().unwrap_or(0.0);
                        for sample in frame.iter_mut() {
                            *sample = value;
                        }
                    }
                },
                err_fn,
                None,
            )
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!(
                "Failed to build output stream: {}", e
            )))?;

        output_stream.play().map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "Failed to start output stream: {}", e
            ))
        })?;

        self.output_stream = Some(output_stream);
        self.running = true;

        println!("[maya_audio] Speaker output stream started at {} Hz.", self.device_sample_rate);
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

        let Some(producer) = &mut self.output_producer else {
            return Ok(0); // Not started yet; silently discard
        };

        // If input rate matches device rate, skip resampling (rare but possible)
        if input_rate == self.device_sample_rate {
            let written = producer.push_slice(&data);
            return Ok(written);
        }

        // Build or reuse the resampler
        let resampler = self.get_or_build_resampler(input_rate)?;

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
                    output_samples += written;
                }
                Err(e) => {
                    eprintln!("[maya_audio] Resampler error: {}", e);
                }
            }
            pos += chunk_size;
        }

        // Handle remaining samples (partial chunk) — pad with silence and process
        let remainder = &data[pos..];
        if !remainder.is_empty() {
            let mut padded = remainder.to_vec();
            padded.resize(chunk_size, 0.0f32);
            let input_frames = vec![padded];
            if let Ok(output_frames) = resampler.process(&input_frames, None) {
                // Only push the valid (non-padded) portion of output
                let valid_out = (remainder.len() as f64
                    * self.device_sample_rate as f64
                    / input_rate as f64)
                    .ceil() as usize;
                let valid_out = valid_out.min(output_frames[0].len());
                let written = producer.push_slice(&output_frames[0][..valid_out]);
                output_samples += written;
            }
        }

        Ok(output_samples)
    }

    /// Write a numpy float32 array to the ring buffer with resampling.
    ///
    /// Zero-copy path: reads directly from the numpy array's memory buffer
    /// without converting to a Python list (.tolist() eliminated).
    ///
    /// Args:
    ///   data: PyReadonlyArray1<f32> — numpy array at input_rate Hz.
    ///   input_rate: Source sample rate (e.g. 24000).
    fn write_numpy(
        &mut self,
        py: Python<'_>,
        data: PyReadonlyArray1<f32>,
        input_rate: u32,
    ) -> PyResult<usize> {
        // Zero-copy: get a Rust slice view into the numpy array's memory
        let slice = data.as_slice().map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "Cannot get contiguous slice from numpy array: {}", e
            ))
        })?;

        // Delegate to write_resampled (copies the slice into a Vec for rubato)
        // Future optimisation: implement rubato directly on the slice reference
        self.write_resampled(slice.to_vec(), input_rate)
    }

    /// Write raw float32 samples directly (no resampling). For debugging only.
    /// Use write_resampled() in production to ensure correct sample rate.
    fn write(&mut self, data: Vec<f32>) -> PyResult<usize> {
        if let Some(producer) = &mut self.output_producer {
            let written = producer.push_slice(&data);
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

    /// Stops the output stream and releases hardware resources.
    fn stop(&mut self) -> PyResult<()> {
        self.output_stream = None;
        self.output_producer = None;
        self.resampler = None;
        self.running = false;
        println!("[maya_audio] Speaker output stream stopped.");
        Ok(())
    }
}

impl AudioEngine {
    /// Build or return the cached SincFixedIn resampler for the given input_rate.
    ///
    /// Resampler is rebuilt if input_rate changes (should not happen in practice —
    /// Kokoro always outputs 24kHz).
    fn get_or_build_resampler(&mut self, input_rate: u32) -> PyResult<&mut SincFixedIn<f32>> {
        if self.resampler.is_none() || self.resampler_input_rate != input_rate {
            let ratio = self.device_sample_rate as f64 / input_rate as f64;

            // SincInterpolationParameters:
            //   sinc_len=256, f_cutoff=0.95, interpolation=Cubic
            //   oversampling_factor=256 — controls anti-aliasing quality
            let params = SincInterpolationParameters {
                sinc_len: 256,
                f_cutoff: 0.95,
                interpolation: SincInterpolationType::Cubic,
                oversampling_factor: 256,
                window: WindowFunction::BlackmanHarris2,
            };

            // chunk_size=1024: processes 1024 input samples per call (~42ms at 24kHz)
            let resampler = SincFixedIn::<f32>::new(
                ratio,
                2.0,   // max_resample_ratio_relative (allows ±2× dynamic adjustment)
                params,
                1024,  // chunk_size — input frames per process() call
                1,     // channels (mono)
            )
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!(
                "Failed to build resampler ({} → {} Hz): {}", input_rate, self.device_sample_rate, e
            )))?;

            println!(
                "[maya_audio] Resampler built: {} Hz → {} Hz (ratio={:.4})",
                input_rate, self.device_sample_rate, ratio
            );

            self.resampler = Some(resampler);
            self.resampler_input_rate = input_rate;
        }
        Ok(self.resampler.as_mut().unwrap())
    }
}

/// Python module entry point.
#[pymodule]
fn maya_audio(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<AudioEngine>()?;
    Ok(())
}
