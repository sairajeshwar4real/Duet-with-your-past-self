"""Duet With Your Past Self: record, preprocess, mine licks, fine-tune and jam live.

    python duet.py ports [--monitor PORT]
    python duet.py record --participant P01 --loop blues --bpm 90
    python duet.py preprocess [--participant P01] [--cutoff 2026-12-03]
    python duet.py licks --participant P01
    python duet.py finetune --participant P01 [--lora]
    python duet.py generate --midi take.mid --start 20 --end 30 --model base --out cont.mid
    python duet.py jam --participant P01 --mode callresponse --model personal

All settings live in config.yaml; every command takes --config PATH.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import heapq
import itertools
import json
import logging
import math
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Sequence

import mido
import torch
import torch.nn.functional as F
import yaml
from anticipation import ops
from anticipation.config import CONTEXT_SIZE, EVENT_SIZE, M, MAX_DUR, MAX_PITCH, MAX_TIME, TIME_RESOLUTION
from anticipation.sample import future_logits, nucleus, safe_logits
from anticipation.vocab import (AUTOREGRESS, CONTROL_OFFSET, DUR_OFFSET, NOTE_OFFSET, REST, SEPARATOR, TIME_OFFSET,
                                VOCAB_SIZE)

log = logging.getLogger("duet")
ROOT = Path(__file__).resolve().parent
PAST_TRAIN, PAST_VALID, PRESENT = "past_train", "past_valid", "present"
CHUNK = EVENT_SIZE * M  # 1023 tokens per training chunk (+1 flag token)


# =========================================================================== config


class Config(SimpleNamespace):
    """config.yaml as nested attributes (cfg.jam.gap_beats); paths resolve against the repo root."""

    def path(self, name: str) -> Path:
        return self.resolve(getattr(self.paths, name))

    def resolve(self, p: str) -> Path:
        p = Path(p)
        return p if p.is_absolute() else ROOT / p


def _ns(d: dict) -> SimpleNamespace:
    return SimpleNamespace(**{k: _ns(v) if isinstance(v, dict) else v for k, v in d.items()})


def load_config(path: Optional[str | Path] = None) -> Config:
    data = yaml.safe_load(Path(path or ROOT / "config.yaml").read_text()) or {}
    return Config(**{k: _ns(v) if isinstance(v, dict) else v for k, v in data.items()})


def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")


# =========================================================================== notes & tokens


@dataclass(frozen=True)
class Note:
    onset_s: float
    dur_s: float
    pitch: int
    velocity: int = 64

    @property
    def offset_s(self) -> float:
        return self.onset_s + self.dur_s

    def shifted(self, dt_: float) -> "Note":
        return replace(self, onset_s=self.onset_s + dt_)

    def to_dict(self) -> dict:
        return asdict(self)


def sort_notes(notes) -> list[Note]:
    return sorted(notes, key=lambda n: (n.onset_s, n.pitch))


def notes_to_events(notes, instrument: int = 0) -> list[int]:
    """Notes -> anticipation events [time, dur, note] in 10 ms ticks (durations clamped to [1, MAX_DUR-1])."""
    ev: list[int] = []
    for n in sort_notes(notes):
        if not 0 <= n.pitch < MAX_PITCH or n.onset_s < 0:
            raise ValueError(f"bad note {n}")
        dur = min(max(round(n.dur_s * TIME_RESOLUTION), 1), MAX_DUR - 1)
        ev += [TIME_OFFSET + round(n.onset_s * TIME_RESOLUTION), DUR_OFFSET + dur, NOTE_OFFSET + instrument * MAX_PITCH + n.pitch]
    return ev


def events_to_notes(events: Sequence[int], velocity: int = 64, instrument: Optional[int] = None) -> list[Note]:
    """Events -> notes (REST, SEPARATOR and control tokens skipped)."""
    out = []
    for t, d, n in zip(events[0::3], events[1::3], events[2::3]):
        if n in (REST, SEPARATOR) or n >= CONTROL_OFFSET:
            continue
        instr, pitch = divmod(n - NOTE_OFFSET, MAX_PITCH)
        if instrument is None or instr == instrument:
            out.append(Note((t - TIME_OFFSET) / TIME_RESOLUTION, (d - DUR_OFFSET) / TIME_RESOLUTION, pitch, velocity))
    return sort_notes(out)


def transpose(notes, k: int, lo: int = 21, hi: int = 108) -> Optional[list[Note]]:
    out = [replace(n, pitch=n.pitch + k) for n in notes]
    return out if all(lo <= n.pitch <= hi for n in out) else None


def read_midi(path, with_pedal: bool = False):
    """All non-drum notes of a MIDI file (and its CC64 pedal events if with_pedal)."""
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(str(path))
    insts = [i for i in pm.instruments if not i.is_drum]
    notes = sort_notes(Note(float(n.start), float(n.end - n.start), int(n.pitch), int(n.velocity)) for i in insts for n in i.notes)
    if not with_pedal:
        return notes
    return notes, [(float(c.time), int(c.value)) for i in insts for c in i.control_changes if c.number == 64]


def write_midi(tracks: dict[str, Sequence[Note]], path, bpm: float = 120.0) -> None:
    """Write named note lists as separate tracks of one MIDI file."""
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(initial_tempo=float(bpm))
    for name, notes in tracks.items():
        inst = pretty_midi.Instrument(program=0, name=name)
        inst.notes = [pretty_midi.Note(velocity=int(n.velocity), pitch=int(n.pitch), start=float(n.onset_s), end=float(n.onset_s + max(n.dur_s, 0.01))) for n in notes]
        pm.instruments.append(inst)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(path))


# =========================================================================== MIDI ports, timing, metronome


def _match_port(name: Optional[str], available: list[str], kind: str) -> str:
    if not available:
        raise RuntimeError(f"No MIDI {kind} ports found. Is the keyboard / MidiKeys running?")
    if name is None or name in available:
        return name or available[0]
    hits = [p for p in available if name.lower() in p.lower()]
    if len(hits) != 1:
        raise RuntimeError(f"MIDI {kind} port '{name}' {'is ambiguous' if hits else 'not found'}: {hits or available}")
    return hits[0]


def open_input(name: Optional[str] = None, callback=None):
    port = _match_port(name, mido.get_input_names(), "input")
    log.info("Opening MIDI input: %s", port)
    return mido.open_input(port, callback=callback)


def open_output(name: Optional[str] = None, virtual_name: str = "Duet AI"):
    """Named output port, or a virtual port (visible to GarageBand / any DAW) if name is None."""
    if name is None:
        log.info("Creating virtual MIDI output port '%s'", virtual_name)
        return mido.open_output(virtual_name, virtual=True)
    return mido.open_output(_match_port(name, mido.get_output_names(), "output"))


class MockOutput:
    """Output port stand-in that records (time, message); used by tests and --dry-run."""

    def __init__(self, clock=time.perf_counter) -> None:
        self.clock, self.sent, self.name = clock, [], "mock"
        self._lock = threading.Lock()

    def send(self, msg) -> None:
        with self._lock:
            self.sent.append((self.clock(), msg))

    def close(self) -> None:
        pass


def sleep_until(target: float, clock=time.perf_counter, spin_s: float = 0.002, stop: Optional[threading.Event] = None) -> bool:
    """Coarse sleep then busy-wait the last spin_s; returns False if stop was set."""
    while (remaining := target - clock()) > 0:
        if stop is not None and stop.is_set():
            return False
        if remaining > spin_s:
            (stop.wait if stop is not None else time.sleep)(min(remaining - spin_s, 0.05))
    return True


@dataclass
class Grid:
    """Fixed-tempo beat grid; beat 0 at origin_s (session seconds)."""
    bpm: float
    beats_per_bar: int = 4
    origin_s: float = 0.0

    @property
    def beat_s(self) -> float:
        return 60.0 / self.bpm

    @property
    def bar_s(self) -> float:
        return self.beat_s * self.beats_per_bar

    def next_beat(self, t: float, every: float = 1.0) -> float:
        """First beat (multiple of `every` beats) at or after t."""
        return self.origin_s + math.ceil((t - self.origin_s) / self.beat_s / every - 1e-9) * every * self.beat_s


class Metronome:
    """Clicks on a MIDI channel in a background thread; the count-in ends exactly at t0."""

    def __init__(self, port, bpm: float, cfg: Config, clock=time.perf_counter) -> None:
        self.port, self.bpm, self.c, self.clock = port, bpm, cfg.click, clock
        self.bpb, self.channel = cfg.tempo.beats_per_bar, cfg.midi.click_channel - 1
        self.count_in_s = self.c.count_in_bars * self.bpb * 60.0 / bpm
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self, t0: Optional[float] = None) -> float:
        self.t0 = t0 if t0 is not None else self.clock() + self.count_in_s + 0.2
        self._thread.start()
        return self.t0

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)

    def _run(self) -> None:
        beat = -self.c.count_in_bars * self.bpb
        while sleep_until(self.t0 + beat * 60.0 / self.bpm, self.clock, stop=self._stop):
            accent = beat % self.bpb == 0
            note = self.c.accent_note if accent else self.c.normal_note
            self.port.send(mido.Message("note_on", channel=self.channel, note=note, velocity=self.c.accent_velocity if accent else self.c.normal_velocity))
            sleep_until(self.clock() + self.c.note_length_s, self.clock, stop=self._stop)
            self.port.send(mido.Message("note_off", channel=self.channel, note=note, velocity=0))
            beat += 1


def cmd_ports(args, cfg) -> None:
    if args.monitor is None:
        log.info("MIDI inputs: %s", mido.get_input_names())
        log.info("MIDI outputs: %s", mido.get_output_names())
        return
    with open_input(args.monitor or None) as port:
        log.info("Monitoring %s, Ctrl-C to stop", port.name)
        try:
            for msg in port:
                log.info("%s", msg)
        except KeyboardInterrupt:
            pass


# =========================================================================== record


SESSION_FIELDS = ["participant", "date", "time", "loop", "bpm", "duration_s", "n_notes", "port", "midi_path", "sidecar_path"]


class Recorder:
    """Thread-safe rtmidi callback collecting (perf_counter time, message)."""

    def __init__(self, clock=time.perf_counter) -> None:
        self.clock, self.messages, self._lock = clock, [], threading.Lock()

    def handle(self, msg) -> None:
        if msg.type in ("note_on", "note_off", "control_change"):
            with self._lock:
                self.messages.append((self.clock(), msg))

    def snapshot(self, t0: float) -> list:
        with self._lock:
            return [(t - t0, m) for t, m in self.messages]


def messages_to_midifile(timed, bpm: float, ticks_per_beat: int = 480) -> mido.MidiFile:
    """(seconds, message) pairs -> one-track MIDI on channel 1; negative times (count-in) clip to 0."""
    mid = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    track = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)), mido.MetaMessage("time_signature", numerator=4, denominator=4),
                            mido.Message("program_change", program=0)])
    mid.tracks.append(track)
    last = 0
    for t, msg in sorted(timed, key=lambda x: x[0]):
        tick = round(max(t, 0.0) * ticks_per_beat * bpm / 60.0)
        track.append(msg.copy(channel=0, time=tick - last))
        last = tick
    track.append(mido.MetaMessage("end_of_track"))
    return mid


def save_session(raw_dir, participant, loop, bpm, started_at: dt.datetime, timed, port, ticks_per_beat=480, extra=None) -> tuple[Path, Path]:
    """Write <raw>/<P>/<date>_<time>_<loop>.mid + .json sidecar (never overwrites) and append to sessions.csv."""
    raw_dir = Path(raw_dir)
    out = raw_dir / participant
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{started_at:%Y-%m-%d_%H%M}_{''.join(c if c.isalnum() or c in '-_' else '-' for c in loop) or 'free'}"
    midi_path, n = out / f"{stem}.mid", 1
    while midi_path.exists():
        midi_path, n = out / f"{stem}-{n}.mid", n + 1
    side = midi_path.with_suffix(".json")
    messages_to_midifile(timed, bpm, ticks_per_beat).save(str(midi_path))
    n_notes = sum(1 for _, m in timed if m.type == "note_on" and m.velocity > 0)
    meta = {"participant": participant, "date": f"{started_at:%Y-%m-%d}", "time": f"{started_at:%H:%M}", "datetime": started_at.isoformat(timespec="seconds"),
            "loop": loop, "bpm": bpm, "duration_s": round(max([t for t, _ in timed] + [0.0]), 3), "n_notes": n_notes, "port": port,
            "midi_file": midi_path.name, **(extra or {})}
    side.write_text(json.dumps(meta, indent=2))
    csv_path = raw_dir / "sessions.csv"
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SESSION_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({**meta, "midi_path": str(midi_path.relative_to(raw_dir)), "sidecar_path": str(side.relative_to(raw_dir))})
    log.info("Saved %s (%d notes, %.1f s)", midi_path, n_notes, meta["duration_s"])
    return midi_path, side


def cmd_record(args, cfg) -> None:
    bpm = args.bpm or cfg.tempo.bpm
    rec = Recorder()
    in_port = open_input(args.in_port or cfg.midi.input_port, callback=rec.handle)
    out_port = metro = None
    started = dt.datetime.now()
    if args.click or cfg.click.enabled:
        out_port = open_output(cfg.midi.output_port, cfg.midi.virtual_output_name)
        metro = Metronome(out_port, bpm, cfg)
        t0 = metro.start()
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
        for p in (metro, in_port, out_port):
            if p is not None:
                (p.stop if p is metro else p.close)()
        timed = rec.snapshot(t0)
        if any(m.type == "note_on" for _, m in timed):
            save_session(cfg.path("raw_dir"), args.participant, args.loop, bpm, started, timed, in_port.name, cfg.record.ticks_per_beat, {"click": bool(metro)})
        else:
            log.warning("No notes recorded; nothing saved.")


# =========================================================================== preprocess


def apply_sustain(notes, cc, threshold: int = 64) -> list[Note]:
    """Extend releases inside a pedal-down interval to the pedal release (cut at a re-strike of the same pitch)."""
    notes = sort_notes(notes)
    if not cc:
        return notes
    intervals, down = [], None
    for t, v in sorted(cc):
        if v >= threshold and down is None:
            down = t
        elif v < threshold and down is not None:
            intervals.append((down, t))
            down = None
    if down is not None:
        intervals.append((down, max(n.offset_s for n in notes)))
    out, nxt = [None] * len(notes), {}
    for i in range(len(notes) - 1, -1, -1):
        n = notes[i]
        end = next((u for d, u in intervals if d <= n.offset_s < u), n.offset_s)
        if n.pitch in nxt and end > nxt[n.pitch]:
            end = max(nxt[n.pitch], n.offset_s)
        out[i], nxt[n.pitch] = Note(n.onset_s, end - n.onset_s, n.pitch, n.velocity), n.onset_s
    return out


def clean_notes(notes, cc, pc) -> list[Note]:
    """Drop too-short / out-of-range notes, apply sustain, trim leading silence."""
    kept = apply_sustain([n for n in notes if n.dur_s >= pc.min_note_s and pc.pitch_min <= n.pitch <= pc.pitch_max], cc, pc.sustain_threshold)
    return [n.shifted(-kept[0].onset_s) for n in kept] if kept else []


@dataclass
class Session:
    participant: str
    stem: str
    midi_path: Path
    datetime: dt.datetime
    bpm: float
    meta: dict = field(default_factory=dict)
    period: str = ""
    notes: list = field(default_factory=list)


def discover_sessions(raw_dir, participant, default_bpm=90.0) -> list[Session]:
    """All raw *.mid sessions of a participant, dated by their sidecar (or file name)."""
    out = []
    for midi in sorted((Path(raw_dir) / participant).glob("*.mid")):
        meta = json.loads(midi.with_suffix(".json").read_text()) if midi.with_suffix(".json").exists() else {}
        if "datetime" in meta:
            when = dt.datetime.fromisoformat(meta["datetime"])
        elif m := re.search(r"(\d{4}-\d{2}-\d{2})_(\d{4})", midi.stem):
            when = dt.datetime.strptime(m.group(1) + m.group(2), "%Y-%m-%d%H%M")
        else:
            log.warning("Cannot date %s; skipping", midi)
            continue
        out.append(Session(participant, midi.stem, midi, when, float(meta.get("bpm", default_bpm)), meta))
    return sorted(out, key=lambda s: (s.datetime, s.stem))


def split_sessions(sessions, cutoff_date=None, valid_fraction=0.1, seed=0) -> dict[str, list[Session]]:
    """Past = before cutoff_date, else the first half of recording days; some Past held out for validation."""
    sessions = sorted(sessions, key=lambda s: (s.datetime, s.stem))
    days = sorted({s.datetime.date() for s in sessions})
    if cutoff_date:
        is_past = lambda s: s.datetime.date() < dt.date.fromisoformat(cutoff_date)  # noqa: E731
    elif len(days) >= 2:
        is_past = lambda s: s.datetime.date() in days[: math.ceil(len(days) / 2)]  # noqa: E731
    else:
        k = math.ceil(len(sessions) / 2)
        is_past = lambda s: sessions.index(s) < k  # noqa: E731
    past = [s for s in sessions if is_past(s)]
    n_valid = max(1, round(valid_fraction * len(past))) if len(past) >= 2 and valid_fraction > 0 else 0
    valid = set(random.Random(seed).sample(range(len(past)), n_valid))
    return {PAST_TRAIN: [s for i, s in enumerate(past) if i not in valid], PAST_VALID: [s for i, s in enumerate(past) if i in valid],
            PRESENT: [s for s in sessions if not is_past(s)]}


def augment(notes, pc) -> list[list[Note]]:
    """Every transposition in [transpose_min, transpose_max] that stays in the piano range."""
    return [t for k in range(pc.transpose_min, pc.transpose_max + 1) if (t := transpose(notes, k, pc.pitch_min, pc.pitch_max)) is not None]


def build_sequences(tracks, time_split=True, allow_short=True, tail_window=True, min_short_events=16) -> tuple[list[list[int]], int]:
    """Training sequences in anticipation/tokenize.py format: AUTOREGRESS + <=1023 tokens of relativized events.

    Tracks are [SEPARATOR]*3 + REST-padded events, concatenated and chunked. With time_split a chunk is cut early
    when its time span would reach MAX_TIME (so sparse playing isn't dropped); otherwise fixed 1023-token chunks
    and over-long chunks are dropped (reference behaviour). Returns (sequences, n_dropped).
    """
    stream: list[int] = []
    for notes in tracks:
        if notes:
            ev = notes_to_events(notes)
            stream += [SEPARATOR] * 3 + ops.pad(ev, ops.max_time(ev, seconds=False))
    seqs, dropped = [], 0

    def finish(chunk):
        nonlocal dropped
        seq = ops.translate(chunk, -ops.min_time(chunk, seconds=False), seconds=False)
        if ops.max_time(seq, seconds=False) >= MAX_TIME:
            dropped += 1
        else:
            seqs.append([AUTOREGRESS] + seq)

    if time_split:
        i = 0
        while i < len(stream):
            end, base, j = min(i + CHUNK, len(stream)), None, i
            while j < end:
                if stream[j + 2] == SEPARATOR:
                    base = 0
                else:
                    t = stream[j] - TIME_OFFSET
                    base = t if base is None else base
                    if t - base >= MAX_TIME:
                        break
                j += 3
            if j - i == CHUNK or (allow_short and (j - i) // 3 >= min_short_events):
                finish(stream[i:j])
            i = j
        return seqs, dropped
    for i in range(len(stream) // CHUNK):
        finish(stream[i * CHUNK:(i + 1) * CHUNK])
    if tail_window and len(stream) % CHUNK and len(stream) >= CHUNK:
        finish(stream[-CHUNK:])
    if allow_short and 0 < len(stream) < CHUNK:
        finish(stream)
    return seqs, dropped


def write_sequences(seqs, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(" ".join(map(str, s)) + "\n" for s in seqs))


def read_sequences(path) -> list[list[int]]:
    return [[int(t) for t in line.split()] for line in Path(path).read_text().splitlines() if line.strip()]


def load_processed_sessions(processed_dir, participant, periods=None) -> list[Session]:
    """Cleaned sessions written by preprocess (optionally only some periods)."""
    out = []
    for p in sorted((Path(processed_dir) / participant / "sessions").glob("*.json")):
        d = json.loads(p.read_text())
        if periods is None or d["period"] in periods:
            out.append(Session(d["participant"], d["stem"], p, dt.datetime.fromisoformat(d["datetime"]), float(d["bpm"]), period=d["period"],
                               notes=[Note(float(a), float(b), int(c), int(v)) for a, b, c, v in d["notes"]]))
    return sorted(out, key=lambda s: s.datetime)


def list_participants(directory) -> list[str]:
    return sorted(p.name for p in Path(directory).iterdir() if p.is_dir()) if Path(directory).exists() else []


def preprocess_participant(cfg: Config, participant: str, cutoff: Optional[str] = None) -> dict:
    pc = cfg.preprocess
    sessions = discover_sessions(cfg.path("raw_dir"), participant, cfg.tempo.bpm)
    if not sessions:
        raise FileNotFoundError(f"No sessions for {participant} in {cfg.path('raw_dir') / participant}")
    cutoff = cutoff or pc.past_cutoff_date
    split = split_sessions(sessions, cutoff, pc.valid_fraction, pc.seed)
    out = cfg.path("processed_dir") / participant
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    cleaned = {k: [] for k in split}
    for period, group in split.items():
        for s in group:
            notes = clean_notes(*read_midi(s.midi_path, with_pedal=True), pc)
            (out / "sessions" / f"{s.stem}.json").write_text(json.dumps({
                "participant": participant, "stem": s.stem, "datetime": s.datetime.isoformat(timespec="seconds"), "bpm": s.bpm, "period": period,
                "loop": s.meta.get("loop"), "n_notes": len(notes), "notes": [[round(n.onset_s, 4), round(n.dur_s, 4), n.pitch, n.velocity] for n in notes]}))
            if notes:
                cleaned[period].append(notes)
            else:
                log.warning("Session %s has no notes after cleaning", s.stem)
    train_tracks = [t for notes in cleaned[PAST_TRAIN] for t in augment(notes, pc)]
    random.Random(pc.seed).shuffle(train_tracks)
    valid_tracks = [t for notes in cleaned[PAST_VALID] for t in augment(notes, pc)] if pc.augment_valid else cleaned[PAST_VALID]
    train, d1 = build_sequences(train_tracks, pc.time_split, pc.allow_short, pc.tail_window)
    valid, d2 = build_sequences(valid_tracks, pc.time_split, pc.allow_short, pc.tail_window)
    write_sequences(train, out / "train.txt")
    write_sequences(valid, out / "valid.txt")
    summary = {"participant": participant, "cutoff": cutoff, "sessions": {k: [s.stem for s in v] for k, v in split.items()},
               "n_notes": {k: sum(map(len, v)) for k, v in cleaned.items()}, "n_train_sequences": len(train), "n_valid_sequences": len(valid),
               "dropped_sequences_time_overflow": d1 + d2}
    (out / "split.json").write_text(json.dumps(summary, indent=2))
    log.info("%s: %d past_train / %d past_valid / %d present sessions -> %d train / %d valid sequences", participant,
             *(len(split[k]) for k in (PAST_TRAIN, PAST_VALID, PRESENT)), len(train), len(valid))
    if not valid:
        log.warning("%s: no validation sequences; early stopping is disabled", participant)
    return summary


def cmd_preprocess(args, cfg) -> None:
    for p in args.participant or list_participants(cfg.path("raw_dir")):
        preprocess_participant(cfg, p, args.cutoff)


# =========================================================================== dropped licks


def top_line(notes, window_s: float = 0.03) -> list[Note]:
    """Monophonic top line: onsets within window_s of a group's first onset form a chord; keep its highest note."""
    out, group = [], []
    for n in sort_notes(notes):
        if group and n.onset_s - group[0].onset_s > window_s:
            out.append(max(group, key=lambda x: x.pitch))
            group = []
        group.append(n)
    return out + ([max(group, key=lambda x: x.pitch)] if group else [])


def extract_motifs(notes, bpm: float, lc, session: str = "") -> tuple[dict, int]:
    """Motif -> occurrences. A motif of L notes = its L-1 (interval, IOI in 16ths) steps, so it is key- and tempo-invariant."""
    line, beat = top_line(notes, lc.chord_window_s), 60.0 / bpm
    phrases, cur = [], []
    for n in line:  # split at gaps longer than max_ioi_beats
        if cur and n.onset_s - cur[-1].onset_s > lc.max_ioi_beats * beat:
            phrases.append(cur)
            cur = []
        cur.append(n)
    phrases += [cur] if cur else []
    occ = defaultdict(list)
    for ph in phrases:
        st = [(b.pitch - a.pitch, round((b.onset_s - a.onset_s) / beat * lc.subdivisions_per_beat)) for a, b in zip(ph, ph[1:])]
        for L in range(lc.min_len, lc.max_len + 1):
            for i in range(len(ph) - L + 1):
                occ[tuple(st[i:i + L - 1])].append((session, ph[i:i + L], bpm))
    return occ, len(line)


def playable_example(session: str, notes: list[Note], bpm: float) -> dict:
    beat = 60.0 / bpm
    on = [(n.onset_s - notes[0].onset_s) / beat for n in notes]
    durs = [max(min(n.dur_s / beat, (on[i + 1] - on[i]) if i + 1 < len(notes) else 1.0), 0.05) for i, n in enumerate(notes)]
    return {"pitches": [n.pitch - notes[0].pitch for n in notes], "onsets_beats": [round(x, 3) for x in on], "durs_beats": [round(x, 3) for x in durs],
            "velocities": [n.velocity for n in notes], "source_session": session, "source_start_pitch": notes[0].pitch}


def mine_licks(past, present, lc) -> list[dict]:
    """past/present: [(session, bpm, notes)]. drop_score = freq_past / (freq_present + eps), frequencies per 1000 top-line notes."""
    def collect(group):
        counts, examples, total = Counter(), {}, 0
        for name, bpm, notes in group:
            occ, n_line = extract_motifs(notes, bpm, lc, name)
            total += n_line
            for m, lst in occ.items():
                counts[m] += len(lst)
                examples.setdefault(m, lst[0])
        return counts, examples, total

    pc_, ex, pt = collect(past)
    qc, _, qt = collect(present)
    licks = []
    for motif, c in pc_.items():
        if c >= lc.min_past_count:
            fp, fq = 1000.0 * c / max(pt, 1), 1000.0 * qc.get(motif, 0) / max(qt, 1)
            licks.append({"motif": [list(s) for s in motif], "length": len(motif) + 1, "past_count": c, "present_count": qc.get(motif, 0),
                          "past_freq": round(fp, 4), "present_freq": round(fq, 4), "drop_score": round(fp / (fq + lc.eps), 4), "example": playable_example(*ex[motif])})
    if lc.closed_only:  # drop a motif that only ever occurs inside a one-step-longer motif
        contains = lambda lo, sh: any(lo[i:i + len(sh)] == sh for i in range(len(lo) - len(sh) + 1))  # noqa: E731
        licks = [d for d in licks if not any(o["past_count"] == d["past_count"] and len(o["motif"]) == len(d["motif"]) + 1
                                             and contains(o["motif"], d["motif"]) for o in licks)]
    return sorted(licks, key=lambda d: (-d["drop_score"], -d["length"], -d["past_count"]))


def load_licks(path, min_score: float = 0.0, top_k: Optional[int] = None) -> list[dict]:
    if not Path(path).exists():
        return []
    licks = [d for d in json.loads(Path(path).read_text())["licks"] if d["drop_score"] >= min_score]
    return licks[:top_k] if top_k else licks


def choose_lick(licks, rng: random.Random) -> Optional[dict]:
    return rng.choices(list(licks), weights=[max(d["drop_score"], 1e-6) for d in licks])[0] if licks else None


def realize_lick(lick, start_s, beat_s, anchor_pitch, pitch_range=None, velocity=None) -> Optional[list[Note]]:
    """Place a lick at start_s near anchor_pitch, shifted by octaves to fit pitch_range (None if it can't)."""
    lo, hi = (pitch_range or (21, 108))[:2]
    ex = lick["example"]
    base = next((anchor_pitch + o for o in (0, -12, 12, -24, 24, -36, 36) if all(lo <= anchor_pitch + o + r <= hi for r in ex["pitches"])), None)
    if base is None:
        return None
    vels = ex.get("velocities") or [80] * len(ex["pitches"])
    return [Note(start_s + on * beat_s, du * beat_s, base + r, int(velocity if velocity is not None else v))
            for r, on, du, v in zip(ex["pitches"], ex["onsets_beats"], ex["durs_beats"], vels)]


def cmd_licks(args, cfg) -> None:
    sessions = load_processed_sessions(cfg.path("processed_dir"), args.participant)
    if not sessions:
        sys.exit(f"no processed sessions for {args.participant}; run `python duet.py preprocess` first")
    past = [(s.stem, s.bpm, s.notes) for s in sessions if s.period != PRESENT]
    present = [(s.stem, s.bpm, s.notes) for s in sessions if s.period == PRESENT]
    licks = mine_licks(past, present, cfg.licks)
    out = cfg.path("licks_dir") / f"{args.participant}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"participant": args.participant, "params": vars(cfg.licks), "n_past_sessions": len(past),
                               "n_present_sessions": len(present), "licks": licks}, indent=1))
    rows = [f"{i + 1:>2} {d['drop_score']:>7.2f} {d['past_count']:>5} {d['present_count']:>5}  " + " ".join(f"({a:+d},{b})" for a, b in d["motif"])
            for i, d in enumerate(licks[:cfg.licks.top_n_print])]
    log.info("Saved %d licks to %s\n #   score  past  pres  motif (interval, ioi16)\n%s", len(licks), out, "\n".join(rows))


# =========================================================================== fine-tuning


def pick_device(pref: str = "auto") -> str:
    return "mps" if pref in ("auto", "mps") and torch.backends.mps.is_available() else "cpu"


class SequenceDataset(torch.utils.data.Dataset):
    """Causal-LM dataset; shorter sequences are right-padded, masked and ignored in the loss."""

    def __init__(self, seqs) -> None:
        if not seqs:
            raise ValueError("empty dataset")
        L = max(map(len, seqs))
        self.data = torch.zeros((len(seqs), L), dtype=torch.long)
        self.mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            self.data[i, :len(s)], self.mask[i, :len(s)] = torch.tensor(s), 1

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i):
        return {"input_ids": self.data[i], "labels": self.data[i].masked_fill(self.mask[i] == 0, -100), "attention_mask": self.mask[i]}


def finetune(cfg: Config, participant: str, lora: Optional[bool] = None, out_dir=None, device=None, max_steps=None) -> dict:
    """Fine-tune the base model on a participant's Past sequences; saves the model (or LoRA adapter), metrics.json and loss.png."""
    from transformers import AutoModelForCausalLM, EarlyStoppingCallback, Trainer, TrainingArguments, set_seed

    fc = cfg.finetune
    lora = fc.lora if lora is None else lora
    data = cfg.path("processed_dir") / participant
    out = Path(out_dir) if out_dir else cfg.path("models_dir") / participant
    device = pick_device(device or cfg.model.device)
    set_seed(fc.seed)
    train = read_sequences(data / "train.txt")
    valid = read_sequences(data / "valid.txt") if (data / "valid.txt").exists() else []
    if fc.base_mix_path and fc.base_mix_ratio > 0:  # mix in base-style sequences to limit forgetting
        base, rng = read_sequences(cfg.resolve(fc.base_mix_path)), random.Random(fc.seed)
        train += [rng.choice(base) for _ in range(round(fc.base_mix_ratio * len(train)))]
        rng.shuffle(train)
    train_ds, valid_ds = SequenceDataset(train), SequenceDataset(valid) if valid else None
    log.info("Fine-tuning %s on %d train / %d valid sequences (%s, %s)", cfg.model.base_model, len(train), len(valid), "LoRA" if lora else "full", device)
    model = AutoModelForCausalLM.from_pretrained(cfg.model.base_model)
    if lora:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(r=fc.lora_r, lora_alpha=fc.lora_alpha, lora_dropout=fc.lora_dropout, fan_in_fan_out=True,
                                                 target_modules=r".*\.attn\.(c_attn|c_proj)$", bias="none", task_type="CAUSAL_LM"))
    lr = fc.lr_lora if lora else fc.lr_full
    steps = max(1, len(train_ds) // (fc.batch_size * fc.grad_accum)) * fc.eval_every_epochs
    args = TrainingArguments(
        output_dir=str(out / "checkpoints"), per_device_train_batch_size=fc.batch_size, per_device_eval_batch_size=fc.batch_size,
        gradient_accumulation_steps=fc.grad_accum, learning_rate=lr, num_train_epochs=fc.epochs, max_steps=max_steps or -1,
        warmup_steps=fc.warmup_ratio, weight_decay=fc.weight_decay, lr_scheduler_type="cosine", logging_steps=max(1, min(10, steps)),
        eval_strategy="steps" if valid_ds else "no", eval_steps=steps, save_strategy="steps", save_steps=steps, save_total_limit=2,
        load_best_model_at_end=bool(valid_ds), metric_for_best_model="eval_loss" if valid_ds else None, greater_is_better=False,
        report_to="none", use_cpu=device == "cpu", dataloader_pin_memory=False, seed=fc.seed)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=valid_ds,
                      callbacks=[EarlyStoppingCallback(fc.early_stopping_patience)] if valid_ds else [])
    trainer.train()
    out.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(out))
    hist = trainer.state.log_history
    curves = {"train": [{"step": h["step"], "loss": h["loss"]} for h in hist if "loss" in h],
              "valid": [{"step": h["step"], "eval_loss": h["eval_loss"]} for h in hist if "eval_loss" in h]}
    metrics = {"participant": participant, "base_model": cfg.model.base_model, "lora": bool(lora), "learning_rate": lr, "n_train": len(train),
               "n_valid": len(valid), "best_eval_loss": min((c["eval_loss"] for c in curves["valid"]), default=None),
               "global_step": trainer.state.global_step, **curves}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot([c["step"] for c in curves["train"]], [c["loss"] for c in curves["train"]], label="train")
    ax.plot([c["step"] for c in curves["valid"]], [c["eval_loss"] for c in curves["valid"]], "o-", label="valid")
    ax.set(xlabel="step", ylabel="cross-entropy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "loss.png", dpi=120)
    plt.close(fig)
    log.info("Saved %s model to %s (best valid loss: %s)", "LoRA" if lora else "full", out, metrics["best_eval_loss"])
    return metrics


def cmd_finetune(args, cfg) -> None:
    if args.epochs:
        cfg.finetune.epochs = args.epochs
    finetune(cfg, args.participant, lora=args.lora or None, out_dir=args.out, device=args.device, max_steps=args.max_steps)


# =========================================================================== model & constrained sampler


def note_mask(instrument: int = 0, pitch_range=None, allow_rest: bool = True) -> torch.Tensor:
    """Vocab mask, True for allowed note tokens (one instrument, optional pitch range) and REST."""
    lo, hi = pitch_range or (0, MAX_PITCH - 1)
    mask = torch.zeros(VOCAB_SIZE, dtype=torch.bool)
    mask[NOTE_OFFSET + instrument * MAX_PITCH + lo:NOTE_OFFSET + instrument * MAX_PITCH + hi + 1] = True
    mask[REST] = allow_rest
    return mask


class _Stepper:
    """Feeds tokens to a causal LM (with or without KV cache) and returns next-token logits."""

    def __init__(self, model, use_cache: bool = True) -> None:
        self.model, self.use_cache, self.device = model, use_cache, next(model.parameters()).device
        self.past, self.full, self.n_forward = None, [], 0

    def reset(self, tokens):
        self.past, self.full = None, []
        return self.feed(tokens)

    def feed(self, tokens):
        self.full += tokens
        ids = torch.tensor([tokens if self.use_cache else self.full], device=self.device)
        out = self.model(input_ids=ids, past_key_values=self.past if self.use_cache else None, use_cache=self.use_cache)
        self.past = out.past_key_values if self.use_cache else None
        self.n_forward += 1
        return out.logits[0, -1].float().cpu()


@torch.no_grad()
def sample_events(model, prompt, start_tick, end_tick, top_p=0.95, instrument=0, pitch_range=None, max_notes=None, time_budget_s=None,
                  should_stop=None, on_event=None, generator=None, trim_to_tokens=768, use_cache=True) -> tuple[list[int], dict]:
    """Sample events in [start_tick, end_tick) after `prompt` (padded events, ticks < MAX_TIME).

    Follows anticipation.sample.add_token (safe_logits, future_logits, nucleus) with instrument/pitch masks. The time
    offset is kept fixed so the KV cache is reused until the context fills; then the oldest events are trimmed and
    the cache rebuilt.
    """
    if end_tick >= MAX_TIME:
        raise ValueError(f"end_tick {end_tick} must be < MAX_TIME {MAX_TIME}")
    t_start, z, allowed = time.perf_counter(), [AUTOREGRESS], note_mask(instrument, pitch_range)
    max_ev = (CONTEXT_SIZE - 1) // 3 - 1
    trim = max(1, min(trim_to_tokens // 3, max_ev))
    tokens = list(prompt)[-3 * trim:] if len(prompt) // 3 > max_ev else list(prompt)
    offset = ops.min_time(tokens, seconds=False)
    st = _Stepper(model, use_cache)
    logits = st.reset(z + ops.translate(tokens, -offset))
    cur, new_events, n_notes, rebuilds, first, reason = start_tick, [], 0, 0, None, "end_time"
    while True:
        if time_budget_s is not None and time.perf_counter() - t_start > time_budget_s:
            reason = "time_budget"
            break
        if should_stop is not None and should_stop():
            reason = "cancelled"
            break
        new = []
        for i in range(3):
            lg = safe_logits(logits.clone(), len(z) + len(tokens) + len(new) - 1)
            if i == 0:
                lg = future_logits(lg, cur - offset)
            elif i == 2:
                lg[~allowed] = -float("inf")
            new.append(int(torch.multinomial(F.softmax(nucleus(lg, top_p), dim=-1), 1, generator=generator)))
            if i < 2:
                logits = st.feed([new[-1]])
        new[0] += offset
        if (t := new[0] - TIME_OFFSET) >= end_tick:
            break
        tokens += new
        new_events += new
        cur = t
        first = first if first is not None else time.perf_counter() - t_start
        if new[2] != REST:
            n_notes += 1
            if on_event:
                on_event(new)
        if max_notes is not None and n_notes >= max_notes:
            reason = "max_notes"
            break
        if len(tokens) // 3 > max_ev:
            tokens = tokens[-3 * trim:]
            offset = ops.min_time(tokens, seconds=False)
            logits, rebuilds = st.reset(z + ops.translate(tokens, -offset)), rebuilds + 1
        else:
            logits = st.feed([new[2]])
    el = time.perf_counter() - t_start
    return new_events, {"elapsed_s": el, "n_notes": n_notes, "n_events": len(new_events) // 3, "n_forward": st.n_forward,
                        "ms_per_forward": 1000 * el / max(st.n_forward, 1), "stop_reason": reason, "context_rebuilds": rebuilds, "first_event_latency_s": first}


def _recent_velocity(notes, default: int = 80) -> int:
    v = [n.velocity for n in list(notes)[-16:]]
    return round(sum(v) / len(v)) if v else default


class AnticipationBackend:
    """Anticipatory Music Transformer (base or fine-tuned) behind the continue_notes interface used by jam and evaluation."""
    name = "anticipation"

    def __init__(self, model, history_s=20.0, top_p=0.95, trim_to_tokens=768, use_cache=True) -> None:
        self.model, self.history_s, self.top_p, self.trim, self.use_cache, self.last_stats = model, history_s, top_p, trim_to_tokens, use_cache, {}

    def continue_notes(self, history, start_s, end_s, top_p=None, instrument=0, pitch_range=None, max_notes=None, time_budget_s=None,
                       on_note=None, should_stop=None, seed=None, velocity=None) -> list[Note]:
        """Notes with onsets in [start_s, end_s) continuing `history` (absolute seconds); on_note streams each note as sampled."""
        if end_s <= start_s:
            return []
        w0 = max(0.0, start_s - self.history_s)
        hist = sort_notes(n for n in history if w0 <= n.onset_s < start_s)
        vel = velocity if velocity is not None else _recent_velocity(hist)
        start_tick, end_tick = round((start_s - w0) * TIME_RESOLUTION), round((end_s - w0) * TIME_RESOLUTION)
        if end_tick >= MAX_TIME:
            raise ValueError(f"history_s + continuation ({end_s - w0:.1f} s) must stay under {MAX_TIME // TIME_RESOLUTION} s")
        prompt = ops.pad(notes_to_events([n.shifted(-w0) for n in hist]), start_tick)
        emit = (lambda ev: [on_note(n.shifted(w0)) for n in events_to_notes(ev, vel)]) if on_note else None
        new, stats = sample_events(self.model, prompt, start_tick, end_tick, top_p or self.top_p, instrument, pitch_range, max_notes, time_budget_s,
                                   should_stop, emit, torch.Generator().manual_seed(seed) if seed is not None else None, self.trim, self.use_cache)
        self.last_stats = {**stats, "prompt_events": len(prompt) // 3, "window_start_s": w0}
        return [n.shifted(w0) for n in events_to_notes(new, vel, instrument)]


class DummyBackend:
    """Random-walk notes on an 8th-note grid (no model): for development and tests."""
    name = "dummy"

    def __init__(self, bpm=90.0, density=0.7, latency_s=0.0) -> None:
        self.bpm, self.density, self.latency_s, self.last_stats = bpm, density, latency_s, {}

    def continue_notes(self, history, start_s, end_s, top_p=None, instrument=0, pitch_range=None, max_notes=None, time_budget_s=None,
                       on_note=None, should_stop=None, seed=None, velocity=None) -> list[Note]:
        t0, rng = time.perf_counter(), random.Random(seed)
        lo, hi = pitch_range or (21, 108)
        pitch = history[-1].pitch if history else (lo + hi) // 2
        vel = velocity if velocity is not None else _recent_velocity(history)
        step, t, out, reason = 30.0 / self.bpm, start_s, [], "end_time"
        while t < end_s:
            time.sleep(self.latency_s)
            if time_budget_s is not None and time.perf_counter() - t0 > time_budget_s:
                reason = "time_budget"
                break
            if should_stop and should_stop():
                reason = "cancelled"
                break
            if rng.random() < self.density:
                pitch = min(max(pitch + rng.choice([-4, -3, -2, -1, 1, 2, 3, 4]), lo), hi)
                out.append(Note(t, step * 0.9, pitch, vel))
                if on_note:
                    on_note(out[-1])
                if max_notes is not None and len(out) >= max_notes:
                    reason = "max_notes"
                    break
            t += step
        self.last_stats = {"elapsed_s": time.perf_counter() - t0, "n_notes": len(out), "stop_reason": reason, "first_event_latency_s": 0.0}
        return out


def load_backend(spec: str, cfg: Config, participant: Optional[str] = None, device: Optional[str] = None):
    """spec: personal | base | other:P03 | dummy | <path or HF name>. LoRA adapters are merged into their base model."""
    if spec == "dummy" or cfg.model.backend == "dummy":
        return DummyBackend(cfg.tempo.bpm)
    if spec == "personal" and not participant:
        raise ValueError("--model personal needs --participant")
    target = {"personal": str(cfg.path("models_dir") / str(participant)), "base": cfg.model.base_model}.get(spec, spec)
    if spec.startswith("other:"):
        target = str(cfg.path("models_dir") / spec.split(":", 1)[1])
    from transformers import AutoModelForCausalLM

    adapter = Path(target) / "adapter_config.json"
    if adapter.exists():
        from peft import PeftModel

        model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(json.loads(adapter.read_text())["base_model_name_or_path"]), target).merge_and_unload()
    else:
        model = AutoModelForCausalLM.from_pretrained(target)
    log.info("Loaded model %s", target)
    return AnticipationBackend(model.to(pick_device(device or cfg.model.device)).eval(), cfg.model.history_s, cfg.model.top_p, cfg.model.trim_to_tokens)


def cmd_generate(args, cfg) -> None:
    history = [n for n in read_midi(args.midi) if n.onset_s < args.start]
    backend = load_backend(args.model, cfg, args.participant, args.device)
    gen = backend.continue_notes(history, args.start, args.end, top_p=args.top_p, seed=args.seed)
    log.info("Generated %d notes in %.2f s", len(gen), backend.last_stats.get("elapsed_s", 0))
    if args.out:
        write_midi({"prompt": history, "continuation": gen}, args.out, bpm=cfg.tempo.bpm)
        log.info("Wrote %s", args.out)


# =========================================================================== real-time jam


class JsonlLogger:
    """Thread-safe JSONL event log; every record gets the session time t."""

    def __init__(self, path: Optional[Path], session_time) -> None:
        self.session_time, self.records, self._lock = session_time, [], threading.Lock()
        self._f = open(path, "w") if path else None

    def write(self, type_: str, **fields) -> None:
        rec = {"t": round(self.session_time(), 4), "type": type_, **fields}
        with self._lock:
            self.records.append(rec)
            if self._f:
                self._f.write(json.dumps(rec) + "\n")
                self._f.flush()

    def close(self) -> None:
        if self._f:
            self._f.close()


class NoteBuffer:
    """Human and AI notes on the session timeline (thread-safe)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.human, self.ai, self.active = [], [], {}  # active: pitch -> (onset, velocity)
        self.human_count, self.last_human_off, self.last_human_pitch = 0, -1e9, None

    def note_on(self, pitch, velocity, t) -> Optional[Note]:
        with self._lock:
            done = None
            if pitch in self.active:  # repeated note_on without note_off
                on, vel = self.active.pop(pitch)
                done = Note(on, max(t - on, 0.01), pitch, vel)
                self.human.append(done)
            self.active[pitch] = (t, velocity)
            self.human_count += 1
            self.last_human_pitch = pitch
            return done

    def note_off(self, pitch, t) -> Optional[Note]:
        with self._lock:
            if pitch not in self.active:
                return None
            on, vel = self.active.pop(pitch)
            self.human.append(n := Note(on, max(t - on, 0.01), pitch, vel))
            if not self.active:
                self.last_human_off = t
            return n

    def keys_down(self) -> int:
        with self._lock:
            return len(self.active)

    def add_ai(self, notes) -> None:
        with self._lock:
            self.ai += notes

    def remove_ai_from(self, t) -> int:
        with self._lock:
            before, self.ai = len(self.ai), [n for n in self.ai if n.onset_s < t]
            return before - len(self.ai)

    def snapshot(self, now, since=0.0, include_ai=True) -> list[Note]:
        """Notes with onset in [since, now); held keys get a provisional duration."""
        with self._lock:
            notes = [n for n in self.human if since <= n.onset_s < now] + [Note(on, max(now - on, 0.01), p, v) for p, (on, v) in self.active.items() if since <= on < now]
            notes += [n for n in self.ai if since <= n.onset_s < now] if include_ai else []
        return sort_notes(notes)

    def recent_velocity(self) -> int:
        with self._lock:
            return _recent_velocity(self.human)


@dataclass(order=True)
class _Ev:
    t: float
    seq: int
    kind: str = field(compare=False)
    note_id: int = field(compare=False)
    pitch: int = field(compare=False)
    velocity: int = field(compare=False)
    tag: str = field(compare=False, default="")


class Scheduler:
    """Sends AI note_on/off at precise session times on its own thread."""

    def __init__(self, port, clock, origin: float, channel: int = 0, spin_s: float = 0.002) -> None:
        self.port, self.clock, self.origin, self.channel, self.spin_s = port, clock, origin, channel, spin_s
        self._heap, self._cv, self._seq, self._ids, self._stop = [], threading.Condition(), itertools.count(), itertools.count(), False
        self._sounding, self.performed, self._perf = {}, [], {}
        self._thread = threading.Thread(target=self._run, daemon=True)

    def now(self) -> float:
        return self.clock() - self.origin

    def start(self) -> None:
        self._thread.start()

    def schedule(self, note: Note, tag: str = "") -> int:
        nid = next(self._ids)
        with self._cv:
            heapq.heappush(self._heap, _Ev(note.onset_s, next(self._seq), "on", nid, note.pitch, note.velocity, tag))
            heapq.heappush(self._heap, _Ev(note.onset_s + max(note.dur_s, 0.02), next(self._seq), "off", nid, note.pitch, 0, tag))
            self._cv.notify()
        return nid

    def cancel_from(self, t: float, tag: Optional[str] = None) -> int:
        """Cancel not-yet-started notes (optionally only `tag`) with onset >= t."""
        with self._cv:
            dead = {e.note_id for e in self._heap if e.kind == "on" and e.t >= t and tag in (None, e.tag)}
            if dead:
                self._heap = [e for e in self._heap if e.note_id not in dead]
                heapq.heapify(self._heap)
                self._cv.notify()
            return len(dead)

    def pending(self) -> int:
        with self._cv:
            return sum(e.kind == "on" for e in self._heap)

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        for pitch in list(self._sounding):
            self._send("note_off", pitch, 0)
        self._sounding.clear()

    def _send(self, kind, pitch, velocity) -> None:
        self.port.send(mido.Message(kind, channel=self.channel, note=pitch, velocity=velocity))

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._stop and (not self._heap or self._heap[0].t - self.now() > self.spin_s):
                    self._cv.wait(timeout=max(0.05 if not self._heap else min(0.05, self._heap[0].t - self.now() - self.spin_s), 0.0005))
                if self._stop:
                    return
                ev = self._heap[0]
            while self.now() < ev.t:  # spin the last ~2 ms outside the lock
                pass
            with self._cv:
                if not self._heap or self._heap[0] is not ev:
                    continue  # cancelled while spinning
                heapq.heappop(self._heap)
            self._fire(ev)

    def _fire(self, ev: _Ev) -> None:
        t = self.now()
        if ev.kind == "on":
            if ev.pitch in self._sounding:  # re-trigger: release the previous AI note first
                self._send("note_off", ev.pitch, 0)
                prev = self._perf.get(self._sounding[ev.pitch])
                if prev and prev["off"] is None:
                    prev["off"] = t
            self._send("note_on", ev.pitch, ev.velocity)
            self._sounding[ev.pitch] = ev.note_id
            self._perf[ev.note_id] = rec = {"id": ev.note_id, "pitch": ev.pitch, "velocity": ev.velocity, "on": t, "off": None, "intended_on": ev.t, "tag": ev.tag}
            self.performed.append(rec)
        else:
            if self._sounding.get(ev.pitch) == ev.note_id:
                self._send("note_off", ev.pitch, 0)
                del self._sounding[ev.pitch]
            if (rec := self._perf.get(ev.note_id)) and rec["off"] is None:
                rec["off"] = t

    def performed_notes(self) -> list[Note]:
        end = self.now()
        return [Note(r["on"], max((r["off"] if r["off"] is not None else end) - r["on"], 0.01), r["pitch"], r["velocity"]) for r in self.performed]


class JamEngine:
    """Generation policy for one jam: call-and-response or simultaneous accompaniment, with dropped-lick injection."""

    def __init__(self, backend, jc, grid: Grid, scheduler: Scheduler, logger: JsonlLogger, mode="callresponse", licks=None, rng=None,
                 echo_port=None, echo_channel=1) -> None:
        if mode not in ("callresponse", "simultaneous"):
            raise ValueError(f"unknown mode {mode}")
        self.backend, self.jc, self.grid, self.sched, self.log, self.mode = backend, jc, grid, scheduler, logger, mode
        self.licks, self.rng, self.echo_port, self.echo_channel = licks or [], rng or random.Random(), echo_port, echo_channel
        self.buf, self.stop_event, self._gen_ids = NoteBuffer(), threading.Event(), itertools.count()
        self.state = SimpleNamespace(paused=False, lick_prob=jc.lick_prob, response_end=-1e9, responded_to=0, cancel_generation=False)
        self.stats = {"generations": 0, "missed_deadlines": 0, "late_notes": 0, "injections": 0, "ai_notes": 0}

    def now(self) -> float:
        return self.sched.now()

    def on_midi(self, msg) -> None:
        """Input callback (rtmidi thread or FakePlayer)."""
        t = self.now()
        if self.echo_port is not None and msg.type in ("note_on", "note_off"):
            self.echo_port.send(msg.copy(channel=self.echo_channel))
        if msg.type == "note_on" and msg.velocity > 0:
            if done := self.buf.note_on(msg.note, msg.velocity, t):
                self.log.write("human_note", **done.to_dict())
            if self.mode == "callresponse" and self.jc.polite and t < self.state.response_end:  # human came back: stop the answer
                self.state.cancel_generation = True
                n = self.sched.cancel_from(t, tag="response")
                self.buf.remove_ai_from(t)
                self.state.response_end = t
                self.log.write("polite_stop", cancelled=n)
        elif msg.type in ("note_off", "note_on") and (done := self.buf.note_off(msg.note, t)):
            self.log.write("human_note", **done.to_dict())

    def toggle_pause(self) -> None:
        self.state.paused = not self.state.paused
        if self.state.paused:
            t = self.now()
            n = self.sched.cancel_from(t)
            self.buf.remove_ai_from(t)
            self.state.cancel_generation, self.state.response_end = True, t
            self.log.write("control", key="space", paused=True, cancelled=n)
        else:
            self.log.write("control", key="space", paused=False)
        log.info("AI %s", "paused" if self.state.paused else "resumed")

    def change_lick_prob(self, delta: float) -> None:
        self.state.lick_prob = min(1.0, max(0.0, round(self.state.lick_prob + delta, 3)))
        self.log.write("control", key="+" if delta > 0 else "-", lick_prob=self.state.lick_prob)
        log.info("lick_prob = %.2f", self.state.lick_prob)

    def _schedule(self, notes, gen_id, source, tag) -> None:
        for n in notes:
            self.sched.schedule(n, tag=tag)
            self.log.write("ai_note", gen_id=gen_id, source=source, **n.to_dict())
        self.buf.add_ai(notes)
        self.stats["ai_notes"] += len(notes)

    def _maybe_lick(self, start_s, end_s, pitch_range, gen_id, velocity) -> list[Note]:
        """With probability lick_prob, realise a dropped lick starting at start_s near the human's last pitch."""
        if not self.licks or self.rng.random() >= self.state.lick_prob:
            return []
        lick, anchor = choose_lick(self.licks, self.rng), self.buf.last_human_pitch or 60
        notes = [n for n in realize_lick(lick, start_s, self.grid.beat_s, anchor, pitch_range, velocity) or [] if n.onset_s < end_s]
        if notes:
            self.stats["injections"] += 1
            self.log.write("injection", gen_id=gen_id, motif=lick["motif"], drop_score=lick["drop_score"], anchor=anchor, start_s=start_s, notes=[n.to_dict() for n in notes])
        return notes

    def _velocity(self) -> int:
        return self.jc.ai_velocity if self.jc.ai_velocity is not None else self.buf.recent_velocity()

    # -- call-and-response
    def should_respond(self, now: float) -> bool:
        s = self.state
        return (not s.paused and self.buf.human_count > s.responded_to and self.buf.keys_down() == 0 and now >= s.response_end
                and now - self.buf.last_human_off >= self.jc.gap_beats * self.grid.beat_s)

    def respond_once(self) -> None:
        """Generate and stream one answer phrase starting on the next beat."""
        jc, requested, gen_id = self.jc, self.now(), next(self._gen_ids)
        self.state.responded_to, self.state.cancel_generation = self.buf.human_count, False
        start = self.grid.next_beat(requested + jc.latency_margin_s)
        end = self.state.response_end = start + jc.response_bars * self.grid.bar_s
        vel = self._velocity()
        history = self.buf.snapshot(requested, since=max(0.0, start - jc.history_s))
        lick, gen_start = self._maybe_lick(start, end, None, gen_id, vel), start
        if lick:
            self._schedule(lick, gen_id, "lick", "response")
            history, gen_start = sort_notes(history + lick), max(n.onset_s for n in lick) + 0.01
        streamed, late = [], [0]

        def on_note(n: Note) -> None:
            if n.onset_s < self.now() + 0.005:
                late[0] += 1
            else:
                streamed.append(n)
                self._schedule([n], gen_id, "model", "response")

        stop = lambda: self.state.cancel_generation or self.stop_event.is_set()  # noqa: E731
        notes, attempts = [], 0
        while gen_start < end and attempts <= jc.empty_retries and not stop():
            attempts += 1
            notes = self.backend.continue_notes(history, gen_start, end, top_p=jc.top_p, on_note=on_note, velocity=vel, should_stop=stop)
            if streamed:
                break
            gen_start = max(gen_start, self.grid.next_beat(self.now() + jc.latency_margin_s))  # empty answer: resample
        st = self.backend.last_stats
        self.stats["generations"] += 1
        self.stats["late_notes"] += late[0]
        self.log.write("generation", gen_id=gen_id, mode=self.mode, requested_at=requested, start_s=start, end_s=end, latency_s=st.get("elapsed_s"),
                       first_note_latency_s=st.get("first_event_latency_s"), n_notes=len(streamed), n_generated=len(notes), n_late=late[0],
                       n_lick=len(lick), attempts=attempts, stop_reason=st.get("stop_reason"), missed=False)

    # -- simultaneous
    def hop_once(self, now: Optional[float] = None) -> bool:
        """Generate [next_beat, next_beat + lookahead) in pitch_range; False if the deadline was missed."""
        jc = self.jc
        requested, gen_id = self.now() if now is None else now, next(self._gen_ids)
        start = self.grid.next_beat(requested + jc.latency_margin_s) + (jc.lead_beats - 1) * self.grid.beat_s
        end, deadline, vel = start + jc.lookahead_beats * self.grid.beat_s, start - jc.latency_margin_s, self._velocity()
        history = self.buf.snapshot(min(requested, start), since=max(0.0, start - jc.history_s))
        lick = self._maybe_lick(start, end, jc.pitch_range, gen_id, vel)
        gen_start = max(n.onset_s for n in lick) + 0.01 if lick else start
        notes = self.backend.continue_notes(sort_notes(history + lick), gen_start, end, top_p=jc.top_p, pitch_range=jc.pitch_range, velocity=vel,
                                            time_budget_s=max(deadline - self.now(), 0.0), should_stop=self.stop_event.is_set) if gen_start < end else []
        st, finished = self.backend.last_stats, self.now()
        missed = finished > deadline or st.get("stop_reason") == "time_budget"
        self.stats["generations"] += 1
        self.log.write("generation", gen_id=gen_id, mode=self.mode, requested_at=requested, start_s=start, end_s=end, latency_s=st.get("elapsed_s", finished - requested),
                       first_note_latency_s=st.get("first_event_latency_s"), n_notes=0 if missed else len(notes) + len(lick), n_lick=len(lick),
                       stop_reason=st.get("stop_reason"), deadline=deadline, finished_at=finished, missed=missed)
        if missed:
            self.stats["missed_deadlines"] += 1
            self.log.write("missed_deadline", gen_id=gen_id, deadline=deadline, finished_at=finished)
            return False
        if cancelled := self.sched.cancel_from(start, tag="comp"):
            self.log.write("ai_cancelled", gen_id=gen_id, after_t=start, n=cancelled)
        self.buf.remove_ai_from(start)
        self._schedule(lick, gen_id, "lick", "comp")
        self._schedule(notes, gen_id, "model", "comp")
        return True

    def run(self) -> None:
        while not self.stop_event.is_set():
            if self.mode == "simultaneous":
                if not sleep_until(self.grid.next_beat(self.now() + 1e-3, every=self.jc.hop_beats) + self.sched.origin, self.sched.clock, stop=self.stop_event):
                    break
                if self.state.paused:
                    continue
            elif not self.should_respond(self.now()):
                self.stop_event.wait(0.01)
                continue
            try:
                self.hop_once() if self.mode == "simultaneous" else self.respond_once()
            except Exception:  # keep jamming even if one generation fails
                log.exception("generation failed")


class FakePlayer:
    """Replays notes as the "human" by calling engine.on_midi at the right times (--fake-midi)."""

    def __init__(self, engine: JamEngine, notes, speed: float = 1.0) -> None:
        self.engine, self.done = engine, threading.Event()
        self.events = sorted([(n.onset_s / speed, mido.Message("note_on", note=n.pitch, velocity=n.velocity)) for n in notes]
                             + [(n.offset_s / speed - 1e-4, mido.Message("note_off", note=n.pitch)) for n in notes], key=lambda e: (e[0], e[1].type == "note_on"))
        self.duration_s = self.events[-1][0] if self.events else 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        s = self.engine.sched
        for t, msg in self.events:
            if not sleep_until(t + s.origin, s.clock, stop=self.engine.stop_event):
                break
            self.engine.on_midi(msg)
        self.done.set()


def _keyboard_controls(engine: JamEngine):
    """q quit, +/- lick probability, space pause AI. Returns a function that restores the terminal."""
    if not sys.stdin.isatty():
        log.info("stdin is not a TTY: keyboard controls disabled (Ctrl-C to stop)")
        return lambda: None
    import select
    import termios
    import tty

    old = termios.tcgetattr(sys.stdin.fileno())
    tty.setcbreak(sys.stdin.fileno())

    def loop():
        while not engine.stop_event.is_set():
            if select.select([sys.stdin], [], [], 0.1)[0]:
                ch = sys.stdin.read(1)
                if ch in "qQ":
                    engine.log.write("control", key="q")
                    engine.stop_event.set()
                elif ch in "+=-_":
                    engine.change_lick_prob((1 if ch in "+=" else -1) * engine.jc.lick_prob_step)
                elif ch == " ":
                    engine.toggle_pause()

    threading.Thread(target=loop, daemon=True).start()
    return lambda: termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, old)


def cmd_jam(args, cfg) -> None:
    jc = cfg.jam
    for k in ("mode", "model", "partner_label", "lick_prob", "gap_beats", "response_bars", "pitch_range"):
        if getattr(args, k) is not None:
            setattr(jc, k, getattr(args, k))
    jc.polite = jc.polite and not args.no_polite
    bpm = cfg.tempo.bpm = args.bpm or cfg.tempo.bpm
    cfg.model.history_s = jc.history_s
    if not args.show_condition:  # blind: don't reveal which model is loaded
        for name in ("duet", "transformers", "httpx", "httpx2", "huggingface_hub"):
            logging.getLogger(name).setLevel(logging.WARNING)
    backend = load_backend(jc.model, cfg, args.participant, args.device)
    backend.continue_notes([Note(0.0, 0.3, 60, 80), Note(0.5, 0.3, 64, 80)], 1.0, 3.0, max_notes=4, seed=0)  # warm-up
    logging.getLogger("duet").setLevel(logging.INFO)
    licks = load_licks(cfg.path("licks_dir") / f"{args.participant}.json", jc.lick_min_score, jc.lick_top_k)
    if not licks and jc.lick_prob > 0:
        log.warning("No licks for %s (run `python duet.py licks`); injection disabled", args.participant)
    out = MockOutput() if args.dry_run else open_output(cfg.midi.output_port, cfg.midi.virtual_output_name)
    clock = time.perf_counter
    metro = Metronome(out, bpm, cfg, clock) if args.click or cfg.click.enabled else None
    origin = clock() + (metro.count_in_s if metro else 0.0) + 0.3
    started = dt.datetime.now()
    stem = f"{args.participant}_{started:%Y%m%d-%H%M%S}_{jc.mode}_{''.join(c if c.isalnum() else '-' for c in jc.partner_label).strip('-')}"
    logs = cfg.path("logs_dir")
    logs.mkdir(parents=True, exist_ok=True)
    jlog = JsonlLogger(logs / f"{stem}.jsonl", lambda: clock() - origin)
    sched = Scheduler(out, clock, origin, cfg.midi.ai_channel - 1)
    engine = JamEngine(backend, jc, Grid(bpm, cfg.tempo.beats_per_bar), sched, jlog, jc.mode, licks, random.Random(args.seed),
                       echo_port=out if args.fake_midi and not args.dry_run else None)
    jlog.write("session_start", participant=args.participant, mode=jc.mode, condition=jc.model, partner_label=jc.partner_label, backend=backend.name,
               bpm=bpm, started_at=started.isoformat(timespec="seconds"), fake_midi=args.fake_midi, dry_run=args.dry_run, settings=vars(jc), n_licks=len(licks))
    player = FakePlayer(engine, read_midi(args.fake_midi), args.speed) if args.fake_midi else None
    in_port = None if player else open_input(args.in_port or cfg.midi.input_port, callback=engine.on_midi)
    restore = _keyboard_controls(engine)
    gen = threading.Thread(target=engine.run, daemon=True)
    print(f"\n  Jamming with {jc.partner_label}  ({jc.mode}, {bpm:g} bpm)\n  q quit · +/- lick probability · space pause AI\n", flush=True)
    try:
        if metro:
            metro.start(origin)
        sched.start()
        gen.start()
        if player:
            player.start()
        while not engine.stop_event.is_set():
            if (args.seconds and engine.now() >= args.seconds) or (player and player.done.is_set() and engine.now() > player.duration_s + 2 * engine.grid.bar_s + 1):
                break
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop_event.set()
        restore()
        gen.join(timeout=5.0)
        sched.stop()
        for p in (metro, in_port):
            if p is not None:
                (p.stop if p is metro else p.close)()
        jlog.write("session_end", duration_s=engine.now(), **engine.stats)
        jlog.close()
        write_midi({"human": engine.buf.snapshot(1e9, include_ai=False), "ai": sched.performed_notes()}, logs / f"{stem}.mid", bpm=bpm)
        if not args.dry_run:
            out.close()
        log.info("Saved %s.{jsonl,mid} (%s)", logs / stem, ", ".join(f"{k}={v}" for k, v in engine.stats.items()))


# =========================================================================== CLI


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=None)
    common.add_argument("-v", "--verbose", action="store_true")
    common.add_argument("--device", default=None, choices=["auto", "mps", "cpu"])

    p = sub.add_parser("ports", parents=[common], help="list MIDI ports, or --monitor one")
    p.add_argument("--monitor", metavar="PORT", nargs="?", const="")
    p = sub.add_parser("record", parents=[common], help="record a session (Ctrl-C stops and saves)")
    p.add_argument("--participant", required=True)
    p.add_argument("--loop", default="free")
    p.add_argument("--bpm", type=float)
    p.add_argument("--in", dest="in_port")
    p.add_argument("--click", action="store_true")
    p.add_argument("--seconds", type=float)
    p = sub.add_parser("preprocess", parents=[common], help="clean sessions, split Past/Present, build training sequences")
    p.add_argument("--participant", action="append")
    p.add_argument("--cutoff", help="YYYY-MM-DD: sessions before are Past")
    p = sub.add_parser("licks", parents=[common], help="mine dropped licks")
    p.add_argument("--participant", required=True)
    p = sub.add_parser("finetune", parents=[common], help="fine-tune on a participant's Past")
    p.add_argument("--participant", required=True)
    p.add_argument("--lora", action="store_true")
    p.add_argument("--epochs", type=int)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--out")
    p = sub.add_parser("generate", parents=[common], help="continue a MIDI file (listening test)")
    p.add_argument("--midi", required=True)
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--end", type=float, required=True)
    p.add_argument("--model", default="base")
    p.add_argument("--participant")
    p.add_argument("--top-p", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--out")
    p = sub.add_parser("jam", parents=[common], help="jam live (q quit, +/- lick probability, space pause)")
    p.add_argument("--participant", required=True)
    p.add_argument("--mode", choices=["callresponse", "simultaneous"])
    p.add_argument("--model", help="personal | base | other:P03 | dummy | path")
    p.add_argument("--partner-label")
    p.add_argument("--show-condition", action="store_true", help="print which model is loaded (not blind)")
    p.add_argument("--bpm", type=float)
    p.add_argument("--in", dest="in_port")
    p.add_argument("--click", action="store_true")
    p.add_argument("--fake-midi", help="replay this MIDI file as the human (no keyboard needed)")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--dry-run", action="store_true", help="send AI notes to a mock port")
    p.add_argument("--seconds", type=float)
    p.add_argument("--lick-prob", type=float)
    p.add_argument("--gap-beats", type=float)
    p.add_argument("--response-bars", type=int)
    p.add_argument("--no-polite", action="store_true")
    p.add_argument("--pitch-range", type=int, nargs=2, metavar=("LO", "HI"))
    p.add_argument("--seed", type=int)

    args = ap.parse_args(argv)
    setup_logging(args.verbose)
    globals()[f"cmd_{args.cmd}"](args, load_config(args.config))


if __name__ == "__main__":
    main()
