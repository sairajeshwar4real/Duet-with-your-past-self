"""Clean raw sessions, split Past/Present, and build fine-tuning sequences.

Example::

    python -m duet.preprocess                  # all participants in data/raw
    python -m duet.preprocess --participant P01 --cutoff 2026-10-28

Outputs per participant in ``data/processed/P01/``:

* ``sessions/<stem>.json``: cleaned notes + metadata + period (past_train/past_valid/present)
* ``split.json``: which session went where
* ``train.txt`` / ``valid.txt``: one sequence per line, in the format of
  ``anticipation/tokenize.py`` (autoregressive mode, no anticipated controls); see
  :func:`build_sequences` for how sparse playing is handled (``time_split``)

Sequence format: each session (after transposition augmentation) is a track
``[SEPARATOR]*3 + ops.pad(events)``; tracks are concatenated, cut into chunks of
``EVENT_SIZE*M = 1023`` tokens, each chunk relativized with
``ops.translate(seq, -ops.min_time(seq, seconds=False))``, chunks with max time
``>= MAX_TIME`` dropped, and the ``AUTOREGRESS`` flag prepended (1024 tokens).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from anticipation import ops
from anticipation.config import EVENT_SIZE, M, MAX_TIME
from anticipation.vocab import AUTOREGRESS, SEPARATOR, TIME_OFFSET

from duet.config import Config, PreprocessConfig, load_config, setup_logging
from duet.tokens import Note, notes_to_events, sort_notes, transpose

log = logging.getLogger(__name__)

PAST_TRAIN, PAST_VALID, PRESENT = "past_train", "past_valid", "present"
CHUNK = EVENT_SIZE * M  # 1023


# --------------------------------------------------------------------------- cleaning


def pedal_intervals(cc: Sequence[tuple[float, int]], threshold: int = 64, end_time: float = math.inf) -> list[tuple[float, float]]:
    """Turn CC64 ``(time, value)`` events into ``[(down, up), ...]`` intervals."""
    intervals: list[tuple[float, float]] = []
    down: Optional[float] = None
    for t, v in sorted(cc):
        if v >= threshold and down is None:
            down = t
        elif v < threshold and down is not None:
            intervals.append((down, t))
            down = None
    if down is not None:
        intervals.append((down, end_time))
    return intervals


def apply_sustain(notes: Sequence[Note], cc: Sequence[tuple[float, int]], threshold: int = 64) -> list[Note]:
    """Extend note releases that fall inside a pedal-down interval to the pedal release.

    A sustained note is cut short if the same pitch is struck again (re-strike), which
    is what a real piano does.
    """
    notes = sort_notes(notes)
    if not cc:
        return list(notes)
    end_time = max((n.offset_s for n in notes), default=0.0)
    intervals = pedal_intervals(cc, threshold, end_time)
    next_same_pitch: dict[int, float] = {}
    out: list[Note] = [None] * len(notes)  # type: ignore[list-item]
    for i in range(len(notes) - 1, -1, -1):
        n = notes[i]
        end = n.offset_s
        for d, u in intervals:
            if d <= end < u:
                end = u
                break
        nxt = next_same_pitch.get(n.pitch)
        if nxt is not None and end > nxt:
            end = max(nxt, n.offset_s)
        out[i] = Note(n.onset_s, end - n.onset_s, n.pitch, n.velocity)
        next_same_pitch[n.pitch] = n.onset_s
    return out


def load_raw_notes(path: str | Path) -> tuple[list[Note], list[tuple[float, int]]]:
    """Read every non-drum note and every CC64 event from a raw session file."""
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(str(path))
    notes: list[Note] = []
    cc: list[tuple[float, int]] = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        notes += [Note(float(n.start), float(n.end - n.start), int(n.pitch), int(n.velocity)) for n in inst.notes]
        cc += [(float(c.time), int(c.value)) for c in inst.control_changes if c.number == 64]
    return sort_notes(notes), cc


def clean_notes(notes: Sequence[Note], cc: Sequence[tuple[float, int]], cfg: PreprocessConfig) -> list[Note]:
    """Drop short notes (raw duration), apply sustain, merge to one part, trim leading silence.

    Trailing silence disappears automatically because the session ends at the last release.
    """
    kept = [n for n in notes if n.dur_s >= cfg.min_note_s and cfg.pitch_min <= n.pitch <= cfg.pitch_max]
    dropped = len(notes) - len(kept)
    if dropped:
        log.debug("Dropped %d notes (too short or out of piano range)", dropped)
    sustained = apply_sustain(kept, cc, cfg.sustain_threshold)
    if not sustained:
        return []
    t0 = sustained[0].onset_s
    return [n.shifted(-t0) for n in sustained]


# --------------------------------------------------------------------------- sessions & split


@dataclass
class Session:
    participant: str
    stem: str
    midi_path: Path
    datetime: dt.datetime
    bpm: float
    meta: dict = field(default_factory=dict)

    @property
    def date(self) -> dt.date:
        return self.datetime.date()


_STEM_RE = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{4})")


def discover_sessions(raw_dir: Path, participant: str, default_bpm: float = 90.0) -> list[Session]:
    """Find all ``*.mid`` sessions for a participant, sorted by date/time."""
    sessions = []
    for midi in sorted((Path(raw_dir) / participant).glob("*.mid")):
        side = midi.with_suffix(".json")
        meta = json.loads(side.read_text()) if side.exists() else {}
        when: Optional[dt.datetime] = None
        if "datetime" in meta:
            when = dt.datetime.fromisoformat(meta["datetime"])
        elif (m := _STEM_RE.search(midi.stem)) is not None:
            when = dt.datetime.strptime(m.group(1) + m.group(2), "%Y-%m-%d%H%M")
        if when is None:
            log.warning("Cannot determine the date of %s; skipping", midi)
            continue
        sessions.append(Session(participant, midi.stem, midi, when, float(meta.get("bpm", default_bpm)), meta))
    return sorted(sessions, key=lambda s: (s.datetime, s.stem))


def split_sessions(
    sessions: Sequence[Session],
    cutoff_date: Optional[str] = None,
    valid_fraction: float = 0.1,
    seed: int = 0,
) -> dict[str, list[Session]]:
    """Split into Past (train/valid) and Present.

    With ``cutoff_date`` (``YYYY-MM-DD``), sessions strictly before it are Past. Otherwise
    the first half of the participant's *recording days* (rounded up) is Past, so sessions
    from the same day never straddle the split; with a single day we fall back to
    splitting the session list in half. ``valid_fraction`` of Past sessions (at least one
    if there are two or more) is held out for validation.
    """
    sessions = sorted(sessions, key=lambda s: (s.datetime, s.stem))
    if cutoff_date:
        cutoff = dt.date.fromisoformat(cutoff_date)
        past = [s for s in sessions if s.date < cutoff]
        present = [s for s in sessions if s.date >= cutoff]
    else:
        days = sorted({s.date for s in sessions})
        if len(days) >= 2:
            past_days = set(days[: math.ceil(len(days) / 2)])
            past = [s for s in sessions if s.date in past_days]
            present = [s for s in sessions if s.date not in past_days]
        else:
            k = math.ceil(len(sessions) / 2)
            past, present = list(sessions[:k]), list(sessions[k:])

    n_valid = 0
    if len(past) >= 2 and valid_fraction > 0:
        n_valid = max(1, round(valid_fraction * len(past)))
    rng = random.Random(seed)
    valid_idx = set(rng.sample(range(len(past)), n_valid))
    return {
        PAST_TRAIN: [s for i, s in enumerate(past) if i not in valid_idx],
        PAST_VALID: [s for i, s in enumerate(past) if i in valid_idx],
        PRESENT: present,
    }


# --------------------------------------------------------------------------- sequences


def augment_transpositions(notes: Sequence[Note], tmin: int, tmax: int, pitch_min: int = 21, pitch_max: int = 108) -> list[list[Note]]:
    """All transpositions in ``[tmin, tmax]`` that keep every pitch in range (0 always kept)."""
    out = []
    for k in range(tmin, tmax + 1):
        t = transpose(notes, k, pitch_min, pitch_max)
        if t is not None:
            out.append(t)
    return out


def _time_split_bounds(stream: Sequence[int], max_tokens: int = CHUNK) -> list[tuple[int, int]]:
    """Token ranges of at most ``max_tokens`` whose relativized times all stay below ``MAX_TIME``.

    Mirrors ``ops.min_time``/``ops.translate``: events before the first separator in a
    chunk are shifted by the chunk's first event time; events after a separator keep
    their (track-relative) times.
    """
    bounds = []
    i, n = 0, len(stream)
    while i < n:
        end = min(i + max_tokens, n)
        base: Optional[int] = None
        j = i
        while j < end:
            if stream[j + 2] == SEPARATOR:
                base = 0
            else:
                t = stream[j] - TIME_OFFSET
                base = t if base is None else base
                if t - base >= MAX_TIME:
                    break
            j += 3
        bounds.append((i, j))
        i = j
    return bounds


def build_sequences(
    tracks: Sequence[Sequence[Note]],
    tail_window: bool = True,
    allow_short: bool = True,
    time_split: bool = True,
    min_short_events: int = 16,
) -> tuple[list[list[int]], int]:
    """Build training sequences. Returns ``(sequences, n_dropped_for_time)``.

    ``time_split=False`` reproduces ``anticipation/tokenize.py`` exactly: fixed 1023-token
    chunks, and chunks spanning >= 100 s are dropped (``tail_window`` then adds one
    overlapping window covering a leftover tail).

    ``time_split=True`` (default) cuts a chunk early when its relativized time would reach
    ``MAX_TIME`` instead of dropping it, so sparse playing (fewer than ~3.4 events/s,
    REST padding included) is not lost. Such chunks, and the final remainder, are
    shorter than 1024 tokens; :class:`duet.finetune.SequenceDataset` right-pads them with
    ignored labels. The token-level format is unchanged.

    With ``allow_short``, short sequences of at least ``min_short_events`` events are kept,
    so a small validation split is never silently empty.
    """
    concatenated: list[int] = []
    for notes in tracks:
        if not notes:
            continue
        events = notes_to_events(notes)
        events = ops.pad(events, ops.max_time(events, seconds=False))
        concatenated.extend([SEPARATOR, SEPARATOR, SEPARATOR] + events)

    seqs: list[list[int]] = []
    dropped = 0

    def finish(chunk: list[int]) -> None:
        nonlocal dropped
        seq = ops.translate(chunk, -ops.min_time(chunk, seconds=False), seconds=False)
        if ops.max_time(seq, seconds=False) >= MAX_TIME:
            dropped += 1
            return
        seqs.append([AUTOREGRESS] + seq)

    if time_split:
        for a, b in _time_split_bounds(concatenated):
            if b - a == CHUNK or (allow_short and (b - a) // 3 >= min_short_events):
                finish(concatenated[a:b])
        return seqs, dropped

    n_full = len(concatenated) // CHUNK
    for i in range(n_full):
        finish(concatenated[i * CHUNK : (i + 1) * CHUNK])
    if tail_window and len(concatenated) % CHUNK and len(concatenated) >= CHUNK:
        finish(concatenated[-CHUNK:])
    if allow_short and 0 < len(concatenated) < CHUNK:
        finish(concatenated)
    return seqs, dropped


def write_sequences(seqs: Sequence[Sequence[int]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for s in seqs:
            f.write(" ".join(map(str, s)) + "\n")


def read_sequences(path: str | Path) -> list[list[int]]:
    with open(path) as f:
        return [[int(t) for t in line.split()] for line in f if line.strip()]


# --------------------------------------------------------------------------- processed-session I/O


def save_processed_session(out_dir: Path, s: Session, period: str, notes: Sequence[Note]) -> Path:
    path = out_dir / "sessions" / f"{s.stem}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "participant": s.participant, "stem": s.stem, "datetime": s.datetime.isoformat(timespec="seconds"),
        "bpm": s.bpm, "period": period, "loop": s.meta.get("loop"), "n_notes": len(notes),
        "notes": [[round(n.onset_s, 4), round(n.dur_s, 4), n.pitch, n.velocity] for n in notes],
    }
    path.write_text(json.dumps(payload))
    return path


@dataclass
class ProcessedSession:
    participant: str
    stem: str
    datetime: dt.datetime
    bpm: float
    period: str
    notes: list[Note]

    @property
    def is_past(self) -> bool:
        return self.period in (PAST_TRAIN, PAST_VALID)


def load_processed_sessions(processed_dir: Path, participant: str, periods: Optional[Sequence[str]] = None) -> list[ProcessedSession]:
    """Load cleaned sessions written by this module (optionally filtered by period)."""
    out = []
    for p in sorted((Path(processed_dir) / participant / "sessions").glob("*.json")):
        d = json.loads(p.read_text())
        if periods is not None and d["period"] not in periods:
            continue
        notes = [Note(float(a), float(b), int(c), int(v)) for a, b, c, v in d["notes"]]
        out.append(ProcessedSession(d["participant"], d["stem"], dt.datetime.fromisoformat(d["datetime"]), float(d["bpm"]), d["period"], notes))
    return sorted(out, key=lambda s: s.datetime)


def list_participants(directory: Path) -> list[str]:
    return sorted(p.name for p in Path(directory).iterdir() if p.is_dir()) if Path(directory).exists() else []


# --------------------------------------------------------------------------- pipeline


def preprocess_participant(cfg: Config, participant: str, cutoff: Optional[str] = None) -> dict:
    """Run the whole pipeline for one participant; returns summary stats."""
    pc = cfg.preprocess
    sessions = discover_sessions(cfg.path("raw_dir"), participant, cfg.tempo.bpm)
    if not sessions:
        raise FileNotFoundError(f"No sessions for {participant} in {cfg.path('raw_dir') / participant}")
    split = split_sessions(sessions, cutoff or pc.past_cutoff_date, pc.valid_fraction, pc.seed)
    out_dir = cfg.path("processed_dir") / participant

    cleaned: dict[str, list[list[Note]]] = {k: [] for k in split}
    for period, group in split.items():
        for s in group:
            raw, cc = load_raw_notes(s.midi_path)
            notes = clean_notes(raw, cc, pc)
            save_processed_session(out_dir, s, period, notes)
            if notes:
                cleaned[period].append(notes)
            else:
                log.warning("Session %s has no notes after cleaning", s.stem)

    rng = random.Random(pc.seed)
    train_tracks = [t for notes in cleaned[PAST_TRAIN] for t in augment_transpositions(notes, pc.transpose_min, pc.transpose_max, pc.pitch_min, pc.pitch_max)]
    rng.shuffle(train_tracks)
    if pc.augment_valid:
        valid_tracks = [t for notes in cleaned[PAST_VALID] for t in augment_transpositions(notes, pc.transpose_min, pc.transpose_max, pc.pitch_min, pc.pitch_max)]
    else:
        valid_tracks = cleaned[PAST_VALID]

    train, dropped_t = build_sequences(train_tracks, pc.tail_window, pc.allow_short, pc.time_split)
    valid, dropped_v = build_sequences(valid_tracks, pc.tail_window, pc.allow_short, pc.time_split)
    write_sequences(train, out_dir / "train.txt")
    write_sequences(valid, out_dir / "valid.txt")

    summary = {
        "participant": participant,
        "cutoff": cutoff or pc.past_cutoff_date,
        "sessions": {k: [s.stem for s in v] for k, v in split.items()},
        "n_notes": {k: sum(len(n) for n in v) for k, v in cleaned.items()},
        "n_train_sequences": len(train), "n_valid_sequences": len(valid),
        "n_train_tracks_augmented": len(train_tracks),
        "dropped_sequences_time_overflow": dropped_t + dropped_v,
    }
    (out_dir / "split.json").write_text(json.dumps(summary, indent=2))
    log.info("%s: past_train=%d past_valid=%d present=%d sessions -> %d train / %d valid sequences",
             participant, len(split[PAST_TRAIN]), len(split[PAST_VALID]), len(split[PRESENT]), len(train), len(valid))
    if not valid:
        log.warning("%s: no validation sequences (too little held-out Past data); early stopping will be disabled", participant)
    return summary


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Clean sessions, split Past/Present, build fine-tuning sequences.")
    parser.add_argument("--participant", action="append", help="participant ID (repeatable; default: all in raw_dir)")
    parser.add_argument("--cutoff", default=None, help="YYYY-MM-DD: sessions before are Past (default: config or first half)")
    parser.add_argument("--config", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    cfg = load_config(args.config)
    participants = args.participant or list_participants(cfg.path("raw_dir"))
    if not participants:
        parser.error(f"no participants found in {cfg.path('raw_dir')}")
    for p in participants:
        preprocess_participant(cfg, p, args.cutoff)


if __name__ == "__main__":
    main()
