# Measuring Maya's latency and VRAM

This guide explains how to collect real numbers from a live session.
The repo contains **no measured results yet**. Any number you publish should come from a run like the one below, with its log file kept.

## What gets recorded

The server appends one JSON line per turn to `logs/turns.jsonl`. The `logs/` folder is git-ignored.

- One `header` line per server start. It records Python/OS, STT model, device and compute type, LLM file name, `n_gpu_layers`, `n_ctx`, TTS file and voice, Rust audio on/off, device sample rate, and GPU name, driver and total memory.
- One `turn` line per utterance:
  - `marks_ms`: milliseconds since VAD reported end of speech (`speech_end` = 0).
  - `values`: status, utterance length, token count, tokens/s, first TTS chunk length, and similar.
  - `vram_mb`: VRAM in use at each phase boundary.

**Privacy:** records contain IDs, timestamps, lengths and counts only. They never contain transcript text or audio.

| Mark | Where it is taken |
|---|---|
| `speech_end` | VAD reports end of speech (`main.py`, websocket loop) |
| `lock_acquired` | Pipeline starts (inference lock taken) |
| `stt_load_start/end` | Only on turns that (re)load STT |
| `stt_start/end` | `faster-whisper` transcribe |
| `stt_unload_start/end` | Only on turns that unload STT |
| `llm_load_start/end` | Only on the turn that loads the LLM (cold) |
| `llm_stream_start` | `generate_stream()` called |
| `llm_first_token` / `llm_last_token` | First / last streamed token with content |
| `first_sentence` | First sentence out of the LLM stream |
| `tts_first_start/end` | Kokoro synthesis of the first sentence |
| `first_enqueued` | First audio chunk handed to `AudioService` |
| `first_written` | Rust engine finished resample + ring-buffer push |
| `audible` | First non-muted sample after an empty buffer reached the device (Rust cpal callback). Needs the rebuilt `maya_audio`; absent otherwise |
| `stream_end` | LLM → TTS loop finished |

`TTFA_written` = `first_written − speech_end`. This is when the first audio reaches the ring buffer. It is **not** when it is heard; output-device latency comes after it.

`TTFA_audible` = `audible − speech_end`. The Rust callback estimates `audible` as: callback time + the frame's offset in the buffer + cpal's playback-vs-callback estimate. That last term may be 0 on some backends, and the hardware's own DAC latency is not included. Each turn's record is written about 1 s after the turn ends (`MAYA_TIMING_SETTLE_S`), so a short reply has time to start playing. If the next turn starts sooner than that, `audible` is left out for the earlier turn instead of being guessed.

### Two limits to state when you report numbers

- **`speech_end` is later than the real end of your speech.** Silero waits for a short stretch of silence before it reports "end". So `speech_end` happens a bit after you actually stop talking, and every number here starts from the VAD decision. Only the external recording described below captures the full delay.
- **VRAM readings are taken at phase boundaries, not continuously.** They can miss short peaks inside a phase. For a true peak, also run this in a second terminal during the session:

  ```
  nvidia-smi --query-gpu=timestamp,memory.used --format=csv -lms 100 > logs\nvidia_smi.csv
  ```

## Setup (once)

1. Download the models: `python maya_core\scripts\download_model.py`. Files go to `<repo>\models\`. Set `MAYA_MODELS_DIR` to use another folder. At startup, the server log lists any missing file and the exact path it checked.
2. For VRAM readings, install the optional NVML binding in the venv: `pip install nvidia-ml-py`. Without it, VRAM fields are `null` and everything else still works.
3. Timing logging is on by default. Settings:

   | Variable | Effect |
   |---|---|
   | `MAYA_TIMING=0` | Turns the log file off |
   | `MAYA_TIMING_LOG=<path>` | Writes the log to another file |
   | `MAYA_GPU_INDEX=<n>` | Chooses the NVML GPU |

## Output device (speakers, headphones, Bluetooth)

The server follows the Windows default output device. It checks about once a second (`MAYA_AUDIO_DEVICE_POLL_S`; set it to `0` to stay on the start device). When you plug in headphones or connect Bluetooth, the audio switches there within about a second. Audio that was already buffered for the old device is dropped.

Each turn record stores `audio_device` and `device_sample_rate`. Output latency differs a lot between devices, and Bluetooth adds the most, so compare turns from the same device only. Turns with `device_switched: true` had their audio cut by a switch. Leave them out of latency numbers.

## End of speech, merged messages

`speech_end` is when the VAD has heard `MAYA_VAD_SILENCE_MS` of silence. Every turn's latency is measured from that point. Runs with different silence settings are therefore not directly comparable, and the full delay you hear includes this wait.

| Period | VAD silence | What ends the turn |
|---|---|---|
| before 2026-12-21 | 100 ms | silence |
| 2026-12-21 | 500 ms | silence |
| from 2026-12-21 (Smart Turn on, default) | 300 ms | Smart Turn says the turn is complete, or `MAYA_TURN_MAX_PAUSE_MS` (2000 ms) of total silence |

With Smart Turn on, each turn also has these values, which together explain the gap between `speech_end` and `lock_acquired` (the header line has `turn_detector`, `vad_silence_ms` and the thresholds):

| Value | Meaning |
|---|---|
| `eot_decision` | `complete` (model said done), `timeout` (max pause reached) or `error` (model failed; turn ended on silence) |
| `eot_prob` | model's probability that the turn was complete (≥ `MAYA_TURN_THRESHOLD` = done) |
| `eot_detect_ms` | model run time |
| `eot_wait_ms` | how long the turn was held after `speech_end` |
| `eot_resumes` | times you carried on after a pause within this turn (each is a split avoided) |
| `mic_gaps` | gaps of more than 0.3 s between mic chunks since the previous turn (the browser normally sends one every 32 ms) |
| `mic_gap_max_ms` | longest such gap. Gaps also appear in the server log as "Mic audio gap"; "Event loop was blocked" means the server, not the browser, stalled |

Without Smart Turn (`MAYA_TURN_DETECTOR=0`, or model file missing) the values are absent and the VAD silence is 500 ms.

If you pause, Maya ends the turn anyway, and you keep talking before Maya has said anything, the two parts are merged into one turn:
- The first part's record gets `status: "merged"`, which is left out of latency numbers.

Echo guards (Maya hearing herself on speakers):

| Value | Meaning |
|---|---|
| `heard_during_playback` | the utterance started while Maya was speaking |
| `echo_overlap` | for those, the fraction of the transcript's words that Maya had just said |
| `barge_checks` / `barge_rejects` | since the previous turn: sounds during Maya's replies that were transcribed to decide whether to stop her, and how many were not the user (no words, or her own) |
| `status: "echo"` | dropped as Maya's own voice (`echo_overlap` ≥ `MAYA_ECHO_TEXT_MATCH`); not a user turn |

The header line has `echo_cancel` (WebRTC AEC3 on/off) and `barge_in_min_ms`. Sounds shorter than `barge_in_min_ms` while Maya is speaking are ignored and leave no record; the server log says "ignored ... while Maya was speaking".
- The combined turn has `merged_segments: 2` (or more). Its `speech_end` is the end of the last part.

## How to record 30 warm turns

1. Start from a clean log, so the summary only shows this run: move or delete `logs\turns.jsonl`.
2. Start the backend from the repo root:

   ```
   .venv\Scripts\activate
   cd maya_core
   python -m src.main
   ```

   Then start the UI (`cd maya_ui && npm run dev`) and open `http://localhost:5173`. Or use `start_maya.bat` to start both.
3. Use **headphones**. Maya's voice plays from this machine's speaker, and the browser's echo cancellation cannot remove it. Without headphones, Maya can hear herself and the turns become invalid.
4. Say one short sentence and wait for Maya to finish. Turn 1 is reported separately as COLD, because it pays the LLM load.
5. Do **31 turns**: 1 cold + 30 warm. Keep the sentences similar in length (about 3–6 s) and wait for each reply to finish. Do not interrupt.
6. Stop the server (Ctrl+C).
7. Summarise:

   ```
   python maya_core\scripts\summarize_turns.py
   ```

## A/B test: STT unload each turn vs. keep loaded

STT runs on the CPU by default. `MAYA_STT_UNLOAD_EACH_TURN` controls whether it is unloaded after every transcription:

| Value | Behaviour |
|---|---|
| `auto` (default) | Unload only if `MAYA_STT_DEVICE` is not `cpu`. On CPU, STT stays loaded |
| `always` | Old behaviour: unload every turn, and reload on the next turn (`stt_load` row) |
| `never` | Never unload. Only safe on the GPU if STT and LLM fit together |

At startup, the server logs the active mode. It is also written to the header as `stt_unload_mode` (`unload_each_turn` or `keep_loaded`), and the summary groups turns by it. So both runs can go into the same log:

1. Set `MAYA_STT_UNLOAD_EACH_TURN=always`, start the server, and record 1 cold + 30 warm turns. Stop the server.
2. Set `MAYA_STT_UNLOAD_EACH_TURN=auto` (or unset it), start the server, and record 1 cold + 30 warm turns. Stop the server.
3. Run `python maya_core\scripts\summarize_turns.py`. Compare the `stt_load`, `stt_unload` and `TTFA_*` rows of the two groups.

## How to read the summary

- Turns are grouped by run settings, then split into **WARM** and **COLD**. COLD = the first turn after start, or any turn that loaded the LLM.
- Only turns with status `ok` or `interrupted` count toward latency. The `statuses` line shows everything else (for example `discarded_short`, `empty_transcript`).
- Each row shows `n`, `p50` and `p90` in milliseconds, unless the label says otherwise.
- Rows with too few turns (n < 20) are not reliable for p90.
- Report p50 and p90 with `n`, the hardware from the header, and how `speech_end` is defined. For example: "TTFA (VAD end → first audio written), p50 X ms / p90 Y ms, n = 30 warm turns, RTX 4050 Laptop, STT on CPU".

## The gold standard: an external recording

Internal timestamps cannot see device output latency or the VAD silence wait. To check the true end-to-end delay:

1. Record your voice and the playback together with an external recorder, such as a phone placed between your mouth and the speaker.
2. Use speakers for this test only, or a mic near the headphone cup.
3. For 20 or more turns, measure on the waveform from the end of your speech to the start of Maya's voice.
4. Compare this with `TTFA_written` from the same session. The difference is VAD wait + output latency.
