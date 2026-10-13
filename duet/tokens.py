"""Our own ``Note`` type and its conversion to/from Anticipatory Music Transformer events.

An anticipation *event* is three tokens::

    [TIME_OFFSET + onset_ticks, DUR_OFFSET + dur_ticks, NOTE_OFFSET + instrument*128 + pitch]

with 10 ms ticks (``TIME_RESOLUTION = 100``) and absolute arrival times. Velocity is
not modelled, but we keep it on ``Note`` so it survives in our own logs and MIDI files.

We deliberately do not go through ``anticipation.convert.midi_to_events`` so that the
conversion assumptions (rounding, duration clamping, instrument mapping) are explicit.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Optional, Sequence

from anticipation.config import MAX_DUR, MAX_PITCH, MAX_TIME, TIME_RESOLUTION
from anticipation.vocab import (
    CONTROL_OFFSET,
    DUR_OFFSET,
    NOTE_OFFSET,
    REST,
    SEPARATOR,
    TIME_OFFSET,
)

log = logging.getLogger(__name__)

PIANO = 0


@dataclass(frozen=True)
class Note:
    """A single note. Times are in seconds (absolute within whatever timeline it lives in)."""

    onset_s: float
    dur_s: float
    pitch: int
    velocity: int = 64

    @property
    def offset_s(self) -> float:
        return self.onset_s + self.dur_s

    def shifted(self, dt: float) -> "Note":
        return replace(self, onset_s=self.onset_s + dt)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Note":
        return Note(float(d["onset_s"]), float(d["dur_s"]), int(d["pitch"]), int(d.get("velocity", 64)))


def sort_notes(notes: Iterable[Note]) -> list[Note]:
    """Sort by onset, then pitch (deterministic ordering for tokenization)."""
    return sorted(notes, key=lambda n: (n.onset_s, n.pitch))


def seconds_to_ticks(t: float) -> int:
    return int(round(t * TIME_RESOLUTION))


def ticks_to_seconds(ticks: int) -> float:
    return ticks / float(TIME_RESOLUTION)


# --------------------------------------------------------------------------- events


def notes_to_events(notes: Iterable[Note], instrument: int = PIANO) -> list[int]:
    """Convert notes to a flat anticipation event list (sorted by time).

    Onsets are rounded to 10 ms ticks; durations are clamped to ``[1, MAX_DUR - 1]``
    ticks. Onsets are *not* checked against ``MAX_TIME`` here because long sessions are
    tokenized in absolute time before being cut and relativized (as in
    ``anticipation.tokenize``); call :func:`check_model_range` before feeding a model.
    """
    events: list[int] = []
    for n in sort_notes(notes):
        if not 0 <= n.pitch < MAX_PITCH:
            raise ValueError(f"pitch out of range: {n.pitch}")
        onset = seconds_to_ticks(n.onset_s)
        if onset < 0:
            raise ValueError(f"negative onset: {n.onset_s}")
        dur = min(max(seconds_to_ticks(n.dur_s), 1), MAX_DUR - 1)
        events.extend([TIME_OFFSET + onset, DUR_OFFSET + dur, NOTE_OFFSET + instrument * MAX_PITCH + n.pitch])
    return events


def events_to_notes(
    events: Sequence[int],
    velocity: int = 64,
    instrument: Optional[int] = None,
) -> list[Note]:
    """Convert anticipation events back to notes.

    REST, SEPARATOR and anticipated-control triples are skipped. If ``instrument`` is
    given, only notes of that instrument are returned.
    """
    if len(events) % 3 != 0:
        raise ValueError("event list length must be a multiple of 3")
    notes: list[Note] = []
    for time, dur, note in zip(events[0::3], events[1::3], events[2::3]):
        if note in (REST, SEPARATOR) or note >= CONTROL_OFFSET:
            continue
        code = note - NOTE_OFFSET
        instr, pitch = divmod(code, MAX_PITCH)
        if instrument is not None and instr != instrument:
            continue
        notes.append(Note(ticks_to_seconds(time - TIME_OFFSET), ticks_to_seconds(dur - DUR_OFFSET), pitch, velocity))
    return sort_notes(notes)


def check_model_range(events: Sequence[int]) -> None:
    """Raise if any event time is outside the model's representable range (< 100 s)."""
    for time, _, note in zip(events[0::3], events[1::3], events[2::3]):
        if note == SEPARATOR:
            continue
        if not 0 <= time - TIME_OFFSET < MAX_TIME:
            raise ValueError(f"event time {time - TIME_OFFSET} ticks outside [0, {MAX_TIME})")


# --------------------------------------------------------------------------- note-list ops


def transpose(notes: Iterable[Note], semitones: int, pitch_min: int = 21, pitch_max: int = 108) -> Optional[list[Note]]:
    """Transpose all notes; return ``None`` if any note would leave ``[pitch_min, pitch_max]``."""
    out = [replace(n, pitch=n.pitch + semitones) for n in notes]
    if any(not pitch_min <= n.pitch <= pitch_max for n in out):
        return None
    return out


def window(notes: Iterable[Note], start_s: float, end_s: float) -> list[Note]:
    """Notes whose onset lies in ``[start_s, end_s)`` (durations untouched)."""
    return [n for n in notes if start_s <= n.onset_s < end_s]


def relativize(notes: Iterable[Note], t0: float) -> list[Note]:
    """Shift notes so that time ``t0`` becomes 0."""
    return [n.shifted(-t0) for n in notes]


def clip_durations(notes: Iterable[Note], end_s: float) -> list[Note]:
    """Truncate notes so none sounds past ``end_s`` (notes starting after it are dropped)."""
    out = []
    for n in notes:
        if n.onset_s >= end_s:
            continue
        out.append(replace(n, dur_s=min(n.dur_s, end_s - n.onset_s)))
    return out


# --------------------------------------------------------------------------- MIDI files


def read_midi_notes(path: str | Path, include_drums: bool = False) -> list[Note]:
    """Read all notes from a MIDI file, merged into one list (no sustain handling)."""
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(str(path))
    notes = [
        Note(float(n.start), float(n.end - n.start), int(n.pitch), int(n.velocity))
        for inst in pm.instruments
        if include_drums or not inst.is_drum
        for n in inst.notes
    ]
    return sort_notes(notes)


def write_midi(tracks: dict[str, Sequence[Note]], path: str | Path, bpm: float = 120.0, programs: Optional[dict[str, int]] = None) -> None:
    """Write named note lists as separate instrument tracks of one MIDI file."""
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(initial_tempo=float(bpm))
    for name, notes in tracks.items():
        program = (programs or {}).get(name, 0)
        inst = pretty_midi.Instrument(program=program, name=name)
        for n in notes:
            inst.notes.append(pretty_midi.Note(velocity=int(n.velocity), pitch=int(n.pitch), start=float(n.onset_s), end=float(n.onset_s + max(n.dur_s, 0.01))))
        pm.instruments.append(inst)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(path))
