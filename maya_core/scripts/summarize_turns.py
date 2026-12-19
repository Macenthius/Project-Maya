"""
summarize_turns.py — p50 / p90 latency per stage from logs/turns.jsonl.

Standard library only. Usage (from the repo root):
    python maya_core/scripts/summarize_turns.py
    python maya_core/scripts/summarize_turns.py path/to/turns.jsonl --split-runs

Groups:
  - Turns are grouped by the header that preceded them. By default, runs
    with the same STT unload mode are merged (for A/B tests); --split-runs
    shows every server start separately.
  - Inside a group, COLD turns (first turn after server start, or any turn
    that loaded the LLM) are reported apart from WARM turns.
  - Only turns with status "ok" or "interrupted" are used for latency.
    Force-flushed turns (16 s buffer cap) are skipped unless --include-forced.

All numbers are milliseconds unless the row name says otherwise.
"""

import argparse
import json
import math
import sys
from pathlib import Path

DEFAULT_LOG = Path(__file__).resolve().parents[2] / "logs" / "turns.jsonl"

# (row name, end mark, start mark). A stage is skipped for a turn if either
# mark is missing (e.g. stt_load only exists on turns that loaded STT).
STAGES: list[tuple[str, str, str]] = [
    ("queue_wait", "lock_acquired", "speech_end"),
    ("stt_load", "stt_load_end", "stt_load_start"),
    ("stt", "stt_end", "stt_start"),
    ("stt_unload", "stt_unload_end", "stt_unload_start"),
    ("llm_load", "llm_load_end", "llm_load_start"),
    ("llm_first_token", "llm_first_token", "llm_stream_start"),
    ("llm_first_sentence", "first_sentence", "llm_stream_start"),
    ("llm_generation", "llm_last_token", "llm_first_token"),
    ("tts_first_sentence", "tts_first_end", "tts_first_start"),
    ("enqueue_to_written", "first_written", "first_enqueued"),
    ("written_to_audible", "audible", "first_written"),
    ("TTFA_written", "first_written", "speech_end"),
    ("TTFA_audible", "audible", "speech_end"),
]

# Per-turn values reported as-is (name in record, row label).
VALUES: list[tuple[str, str]] = [
    ("llm_tokens_per_s", "llm_tokens_per_s (tok/s)"),
    ("llm_tokens", "llm_tokens (count)"),
    ("audio_s", "utterance_audio (s)"),
    ("tts_first_audio_s", "tts_first_audio (s)"),
]

LATENCY_STATUSES = {"ok", "interrupted"}


def percentile(values: list[float], pct: float) -> float:
    """Linear-interpolated percentile (same method as numpy's default)."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct / 100.0
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def load(path: Path) -> list[tuple[dict, dict]]:
    """Return (header, turn) pairs. Bad lines are reported and skipped."""
    pairs: list[tuple[dict, dict]] = []
    header: dict = {"run": 0}
    run = 0
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                print(f"warning: line {lineno} is not valid JSON - skipped", file=sys.stderr)
                continue
            if rec.get("type") == "header":
                run += 1
                header = {**rec, "run": run}
            elif rec.get("type") == "turn":
                pairs.append((header, rec))
    return pairs


def is_cold(turn: dict) -> bool:
    """First turn after server start, or a turn that paid the LLM load."""
    values = turn.get("values", {})
    return values.get("server_turn") == 1 or bool(values.get("llm_cold_load"))


def stage_ms(turn: dict, end: str, start: str) -> float | None:
    """Duration between two marks of one turn, or None if either is missing."""
    marks = turn.get("marks_ms", {})
    if end in marks and start in marks:
        return marks[end] - marks[start]
    return None


def describe_group(headers: list[dict]) -> str:
    """One line describing the devices/models of a group's runs."""
    h = headers[0]
    keys = ("stt_device", "stt_compute_type", "stt_unload_mode", "llm_model_file",
            "llm_n_gpu_layers", "gpu_name", "gpu_driver", "rust_audio")
    parts = [f"{k}={h[k]}" for k in keys if k in h]
    return ", ".join(parts) if parts else "(no header line before these turns)"


def print_table(title: str, turns: list[dict]) -> None:
    """Print n / p50 / p90 for every stage, value and VRAM reading."""
    print(f"\n  {title}: {len(turns)} turn(s)")
    if not turns:
        return
    print(f"    {'stage':<28}{'n':>5}{'p50':>11}{'p90':>11}")

    def row(label: str, samples: list[float]) -> None:
        if samples:
            p50, p90 = percentile(samples, 50), percentile(samples, 90)
            print(f"    {label:<28}{len(samples):>5}{p50:>11.1f}{p90:>11.1f}")

    for name, end, start in STAGES:
        row(name + " (ms)", [d for t in turns if (d := stage_ms(t, end, start)) is not None])
    for key, label in VALUES:
        row(label, [t["values"][key] for t in turns
                    if isinstance(t.get("values", {}).get(key), (int, float))])

    # VRAM: highest boundary reading per turn (boundaries, not a true peak).
    per_turn_max = []
    for t in turns:
        readings = [v for v in t.get("vram_mb", {}).values() if isinstance(v, (int, float))]
        if readings:
            per_turn_max.append(max(readings))
    if per_turn_max:
        row("vram_max_boundary (MiB)", per_turn_max)
        print(f"    {'vram_max_boundary, overall':<28}{'':>5}{max(per_turn_max):>11.1f}")
    else:
        print("    vram: no readings (pynvml not installed or no NVIDIA GPU)")


def main() -> int:
    """Entry point. Returns a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("log", nargs="?", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--split-runs", action="store_true",
                        help="report each server start separately")
    parser.add_argument("--include-forced", action="store_true",
                        help="include force-flushed (16 s cap) turns")
    args = parser.parse_args()

    if not args.log.is_file():
        print(f"No timing log at {args.log}. Start the server and talk to Maya first.")
        return 1

    pairs = load(args.log)
    if not pairs:
        print(f"{args.log} has no turn records yet.")
        return 1

    groups: dict[str, list[tuple[dict, dict]]] = {}
    for header, turn in pairs:
        key = (f"run {header['run']}" if args.split_runs
               else f"stt_unload_mode={header.get('stt_unload_mode', 'n/a')}")
        groups.setdefault(key, []).append((header, turn))

    print(f"Timing summary - {args.log}")
    for key, members in groups.items():
        headers = list({h["run"]: h for h, _ in members}.values())
        turns = [t for _, t in members]
        statuses: dict[str, int] = {}
        for t in turns:
            status = t.get("values", {}).get("status", "unknown")
            statuses[status] = statuses.get(status, 0) + 1

        usable = [t for t in turns
                  if t.get("values", {}).get("status") in LATENCY_STATUSES
                  and (args.include_forced or not t.get("values", {}).get("forced_flush"))]

        print("\n" + "=" * 70)
        print(f"{key}  ({len(headers)} server run(s))")
        print(f"  {describe_group(headers)}")
        print(f"  statuses: {dict(sorted(statuses.items()))}")
        print_table("WARM", [t for t in usable if not is_cold(t)])
        print_table("COLD (first turn after start / LLM load)", [t for t in usable if is_cold(t)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
