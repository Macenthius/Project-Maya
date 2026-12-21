# Tuning voice detection to your voice and room

Maya uses Silero VAD (pinned to 6.3) to decide when you start and stop talking.
`MAYA_VAD_THRESHOLD` (default 0.4) controls how sure Silero must be that a 32 ms
chunk is speech. Too low: background noise starts turns. Too high: quiet words
are missed. `MAYA_VAD_SILENCE_MS` (default 500) is how long a silence must last
before your turn ends.

`maya_core/scripts/vad_harness.py` picks these values from recordings of your
own sessions, with your microphone, your voice and your room noise.

## 1. Record

Add to `.env` in the repo root (or set it in the environment), then start Maya:

```
MAYA_RECORD_INPUT=1
```

Each session's mic input, as the server receives it after the browser's echo
cancellation and noise suppression, is saved to `logs/recordings/<session>.wav`.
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
