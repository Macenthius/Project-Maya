# Tuning voice detection to your voice and room

Maya uses Silero VAD (pinned to 6.3) to decide when you start and stop talking.
`MAYA_VAD_THRESHOLD` (default 0.4) controls how sure Silero must be that a 32 ms
chunk is speech. Too low: background noise starts turns. Too high: quiet words
are missed. `MAYA_VAD_SILENCE_MS` is how long a silence must last before
Maya considers whether your turn has ended (see "Pause or done?" below).

`maya_core/scripts/vad_harness.py` picks these values from recordings of your
own sessions, with your microphone, your voice and your room noise.

## 1. Record

Add to `.env` in the repo root (or set it in the environment), then start Maya:

```
MAYA_RECORD_INPUT=1
```

Each session's mic input is saved to `logs/recordings/<session>.wav`, after the
browser's noise suppression and the server's echo cancellation: exactly what the
VAD hears. With echo cancellation on, `<session>.echo.wav` is also written: three channels, the raw mic, Maya's playback as the canceller saw it, and the cleaned mic. It is for checking the echo canceller in your room.
The files stay on this machine. `logs/` is git-ignored.

For a useful recording, 5 to 10 minutes in total is enough:

- stay quiet for about 10 seconds at the start, with your normal background
  (fan, keyboard, street) running;
- then talk as you normally do, including thinking pauses in mid-sentence.

Set `MAYA_RECORD_INPUT=0` (or remove the line) when you are done.

## 2. Analyse

```
.venv\Scripts\python.exe maya_core\scripts\vad_harness.py
```

The first run transcribes each recording with faster-whisper (CPU, about the
length of the audio) to find where your words are. Only the word times are
cached, in `<recording>.words.json`; the words themselves are not saved.

For each Silero version (6.3 in use, and 6.2.1 if the old torch.hub copy is
still cached) the harness prints:

| Column | Meaning |
|---|---|
| recall | share of your word time Silero heard as speech |
| false/min | speech detections with no words in them, per minute of non-speech |
| mid-sent | times your turn would have ended in mid-sentence (you kept going within 3 s) |
| end delay | median time from your last word to the end of your turn |

It chooses the threshold with the fewest false starts and mid-sentence ends
among those that hear at least 95% of your words. Ties go to the highest
threshold, which leaves the most margin against noise. It also prints the
silence sweep and the lengths of your own mid-sentence pauses.

Replaying a file chunk by chunk gives exactly the decisions the live server
would make. Silero's probabilities are computed once, then every setting is
replayed through that version's own `VADIterator`, so the sweep takes seconds.

## 3. Apply

```
.venv\Scripts\python.exe maya_core\scripts\vad_harness.py --write
```

This sets `MAYA_VAD_THRESHOLD` in `.env`, keeping your other lines. Restart
the server to apply it.

## Limits

- Whisper word times are approximate. They are trimmed to the frames that are
  louder than the room's noise floor, but differences of a few hundredths in
  recall are noise.
- A longer silence setting cannot tell a thinking pause from the end of a
  turn; it only waits longer. The silence sweep shows that trade-off.

## Pause or done? (Smart Turn)

Silence alone cannot tell "so I was thinking about the trip, ..." from "what
do you think?". Since 2026-12-21 Maya asks Smart Turn v3
(https://github.com/pipecat-ai/smart-turn, BSD-2-Clause), a small audio
model that listens to how a sentence ends (intonation, rhythm, words):

1. After 300 ms of silence, it scores the last 8 s of your speech (~20-90 ms
   on CPU, no GPU memory).
2. A score of at least `MAYA_TURN_THRESHOLD` (0.5) means you are done, and
   Maya answers.
3. Otherwise Maya waits. If you start talking again, it is the same message.
   If the silence reaches `MAYA_TURN_MAX_PAUSE_MS` (2000 ms, counted from
   your last word), Maya answers anyway.

| Setting | Default | Raise it if | Lower it if |
|---|---|---|---|
| `MAYA_TURN_THRESHOLD` | 0.5 | Maya still jumps in during pauses | Maya waits after you have clearly finished |
| `MAYA_TURN_MAX_PAUSE_MS` | 2000 | your thinking pauses are longer (see the harness's mid-sentence pause p95) | answers feel slow after questions the model misjudges |
| `MAYA_TURN_DETECTOR` | 1 | — | set 0 to switch it off (silence alone, 500 ms) |

`logs/turns.jsonl` records each decision (`eot_decision`, `eot_prob`,
`eot_wait_ms`, `eot_resumes`; see docs/MEASURING.md), so you can check after a
session how often it held on and how long it waited.

The model file `models/smart-turn-v3.2-cpu.onnx` (8.7 MB) is fetched by
`maya_core/scripts/download_model.py`. If it is missing, Maya logs a warning
and ends turns on silence alone.
