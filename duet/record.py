"""Session logger: record a MIDI keyboard improvisation to ``data/raw/<participant>/``.

Example::

    python -m duet.record --participant P01 --loop blues --bpm 90 --click

Writes ``data/raw/P01/2026-10-14_1530_blues.mid`` (raw note_on/off with velocity and
sustain pedal), a JSON sidecar with session metadata, and appends a row to
``data/raw/sessions.csv``. Ctrl-C stops and saves.

Timing: messages are timestamped with ``time.perf_counter()`` in the rtmidi callback.
With ``--click``, file time 0 is the first downbeat after the count-in (anything played
during the count-in is clipped to 0); without it, time 0 is when recording started.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import logging
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import mido

log = logging.getLogger(__name__)

RECORDED_TYPES = {"note_on", "note_off", "control_change"}
SESSIONS_CSV_FIELDS = ["participant", "date", "time", "loop", "bpm", "duration_s", "n_notes", "port", "midi_path", "sidecar_path"]


class Recorder:
    """Collects timestamped MIDI messages (thread-safe; used as an rtmidi callback)."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self.clock = clock
        self._lock = threading.Lock()
        self.messages: list[tuple[float, mido.Message]] = []

    def handle(self, msg: mido.Message) -> None:
        if msg.type not in RECORDED_TYPES:
            return
        t = self.clock()
        with self._lock:
            self.messages.append((t, msg))

    def snapshot(self, t0: float) -> list[tuple[float, mido.Message]]:
        """Messages with times relative to ``t0`` (seconds)."""
        with self._lock:
            return [(t - t0, m) for t, m in self.messages]


def messages_to_midifile(timed: list[tuple[float, mido.Message]], bpm: float, ticks_per_beat: int = 480) -> mido.MidiFile:
    """Convert ``(seconds, message)`` pairs into a single-track MIDI file on channel 1.

    Negative times (count-in) are clipped to 0. Velocity and controllers are preserved.
    """
    mid = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    tempo = mido.bpm2tempo(bpm)
    track.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    track.append(mido.Message("program_change", program=0, channel=0, time=0))
    ticks_per_s = ticks_per_beat * bpm / 60.0
    last_tick = 0
    for t, msg in sorted(timed, key=lambda x: x[0]):
        tick = int(round(max(t, 0.0) * ticks_per_s))
        track.append(msg.copy(channel=0, time=tick - last_tick))
        last_tick = tick
    track.append(mido.MetaMessage("end_of_track", time=0))
    return mid


def session_stem(started_at: dt.datetime, loop: str) -> str:
    safe_loop = "".join(c if c.isalnum() or c in "-_" else "-" for c in loop) or "free"
    return f"{started_at:%Y-%m-%d_%H%M}_{safe_loop}"


def save_session(
    raw_dir: Path,
    participant: str,
    loop: str,
    bpm: float,
    started_at: dt.datetime,
    timed: list[tuple[float, mido.Message]],
    port: str,
    ticks_per_beat: int = 480,
    extra: Optional[dict] = None,
) -> tuple[Path, Path]:
    """Write MIDI + JSON sidecar and append to ``sessions.csv``. Returns (midi, sidecar) paths."""
    out_dir = Path(raw_dir) / participant
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = session_stem(started_at, loop)
    midi_path = out_dir / f"{stem}.mid"
    n = 1
    while midi_path.exists():  # never overwrite an earlier take
        midi_path = out_dir / f"{stem}-{n}.mid"
        n += 1
    sidecar_path = midi_path.with_suffix(".json")

    mid = messages_to_midifile(timed, bpm, ticks_per_beat)
    mid.save(str(midi_path))

    n_notes = sum(1 for _, m in timed if m.type == "note_on" and m.velocity > 0)
    duration = max((t for t, _ in timed), default=0.0)
    meta = {
        "participant": participant,
        "date": started_at.strftime("%Y-%m-%d"),
        "time": started_at.strftime("%H:%M"),
        "datetime": started_at.isoformat(timespec="seconds"),
        "loop": loop,
        "bpm": bpm,
        "duration_s": round(max(duration, 0.0), 3),
        "n_notes": n_notes,
        "port": port,
        "midi_file": midi_path.name,
        **(extra or {}),
    }
    sidecar_path.write_text(json.dumps(meta, indent=2))

    csv_path = Path(raw_dir) / "sessions.csv"
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SESSIONS_CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow({
            "participant": participant, "date": meta["date"], "time": meta["time"], "loop": loop, "bpm": bpm,
            "duration_s": meta["duration_s"], "n_notes": n_notes, "port": port,
            "midi_path": str(midi_path.relative_to(raw_dir)), "sidecar_path": str(sidecar_path.relative_to(raw_dir)),
        })
    log.info("Saved %s (%d notes, %.1f s)", midi_path, n_notes, meta["duration_s"])
    return midi_path, sidecar_path


def main(argv: Optional[list[str]] = None) -> None:
    from duet.click import Metronome, sleep_until
    from duet.config import load_config, setup_logging
    from duet.midi_io import channel_index, open_input, open_output

    parser = argparse.ArgumentParser(description="Record a MIDI keyboard session (Ctrl-C to stop and save).")
    parser.add_argument("--participant", required=True, help="participant ID, e.g. P01")
    parser.add_argument("--loop", default="free", help="name of the backing loop / session type, e.g. blues")
    parser.add_argument("--bpm", type=float, default=None, help="tempo (default: config tempo.bpm)")
    parser.add_argument("--in", dest="in_port", default=None, help="MIDI input port (substring ok; default: config or first)")
    parser.add_argument("--click", action="store_true", help="play a click with count-in on the output port")
    parser.add_argument("--out", dest="out_port", default=None, help="click output port (default: virtual port)")
    parser.add_argument("--seconds", type=float, default=None, help="stop automatically after this many seconds")
    parser.add_argument("--config", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    cfg = load_config(args.config)
    bpm = args.bpm or cfg.tempo.bpm

    rec = Recorder()
    in_port = open_input(args.in_port or cfg.midi.input_port, callback=rec.handle)
    metronome: Optional[Metronome] = None
    out_port = None
    started_at = dt.datetime.now()
    if args.click or cfg.click.enabled:
        out_port = open_output(args.out_port or cfg.midi.output_port, cfg.midi.virtual_output_name)
        c = cfg.click
        metronome = Metronome(out_port, bpm, cfg.tempo.beats_per_bar, channel_index(cfg.midi.click_channel),
                              c.count_in_bars, c.accent_note, c.normal_note, c.accent_velocity, c.normal_velocity, c.note_length_s)
        t0 = metronome.start()
        log.info("Count-in: %d bar(s) at %.0f bpm", c.count_in_bars, bpm)
    else:
        t0 = time.perf_counter()

    log.info("Recording %s / %s from '%s'. Press Ctrl-C to stop and save.", args.participant, args.loop, in_port.name)
    try:
        if args.seconds:
            sleep_until(t0 + args.seconds)
        else:
            while True:
                time.sleep(0.5)
    except KeyboardInterrupt:
        log.info("Stopping...")
    finally:
        if metronome:
            metronome.stop()
        in_port.close()
        if out_port is not None:
            out_port.close()
        timed = rec.snapshot(t0)
        if not any(m.type == "note_on" for _, m in timed):
            log.warning("No notes recorded; nothing saved.")
            return
        save_session(cfg.path("raw_dir"), args.participant, args.loop, bpm, started_at, timed, in_port.name,
                     cfg.record.ticks_per_beat, extra={"click": bool(metronome)})


if __name__ == "__main__":
    main()
