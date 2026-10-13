"""Symbolic style features: pitch-class, interval, IOI and density histograms.

Histogram functions return raw *counts* (so clips can be pooled by summing); use
:func:`normalize` before comparing distributions. Intervals and IOIs are computed on the
monophonic top line (:func:`duet.licks.top_line`) so chords don't produce 0-length IOIs.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from duet.licks import top_line
from duet.tokens import Note

INTERVAL_MAX = 12            # intervals clipped to [-12, 12] -> 25 bins
IOI_MAX_16THS = 16           # IOIs in 16ths clipped to [0, 16] -> 17 bins
DENSITY_MAX = 32             # notes per bar, clipped to [0, 32], bins of 2 -> 17 bins
DENSITY_STEP = 2
FEATURES = ("pitch_class", "interval", "ioi", "density")
BIN_LABELS = {
    "pitch_class": ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"],
    "interval": [str(i) for i in range(-INTERVAL_MAX, INTERVAL_MAX + 1)],
    "ioi": [str(i) for i in range(IOI_MAX_16THS + 1)],
    "density": [str(i) for i in range(0, DENSITY_MAX + 1, DENSITY_STEP)],
}


def normalize(h: np.ndarray) -> np.ndarray:
    """Counts -> probabilities (all-zero stays all-zero)."""
    s = h.sum()
    return h / s if s > 0 else h.astype(float)


def pitch_class_hist(notes: Sequence[Note]) -> np.ndarray:
    h = np.zeros(12)
    for n in notes:
        h[n.pitch % 12] += 1
    return h


def interval_hist(notes: Sequence[Note], chord_window_s: float = 0.03) -> np.ndarray:
    line = top_line(notes, chord_window_s)
    h = np.zeros(2 * INTERVAL_MAX + 1)
    for a, b in zip(line[:-1], line[1:]):
        h[int(np.clip(b.pitch - a.pitch, -INTERVAL_MAX, INTERVAL_MAX)) + INTERVAL_MAX] += 1
    return h


def ioi_hist(notes: Sequence[Note], bpm: float, chord_window_s: float = 0.03) -> np.ndarray:
    line = top_line(notes, chord_window_s)
    sixteenth = 60.0 / bpm / 4
    h = np.zeros(IOI_MAX_16THS + 1)
    for a, b in zip(line[:-1], line[1:]):
        h[int(np.clip(round((b.onset_s - a.onset_s) / sixteenth), 0, IOI_MAX_16THS))] += 1
    return h


def density_hist(notes: Sequence[Note], bpm: float, beats_per_bar: int = 4, start_s: float | None = None, end_s: float | None = None) -> np.ndarray:
    """Histogram of notes-per-bar over consecutive bars covering the clip (empty bars count)."""
    h = np.zeros(DENSITY_MAX // DENSITY_STEP + 1)
    if not notes and (start_s is None or end_s is None):
        return h
    bar = 60.0 / bpm * beats_per_bar
    t0 = min(n.onset_s for n in notes) if start_s is None else start_s
    t1 = max(n.onset_s for n in notes) + 1e-9 if end_s is None else end_s
    n_bars = max(1, int(np.ceil((t1 - t0) / bar - 1e-9)))
    counts = np.zeros(n_bars)
    for n in notes:
        k = int((n.onset_s - t0) // bar)
        if 0 <= k < n_bars:
            counts[k] += 1
    for c in counts:
        h[int(min(c, DENSITY_MAX) // DENSITY_STEP)] += 1
    return h


def feature_hists(notes: Sequence[Note], bpm: float, beats_per_bar: int = 4, start_s: float | None = None, end_s: float | None = None) -> dict[str, np.ndarray]:
    """All four histograms (raw counts) for one clip."""
    return {
        "pitch_class": pitch_class_hist(notes),
        "interval": interval_hist(notes),
        "ioi": ioi_hist(notes, bpm),
        "density": density_hist(notes, bpm, beats_per_bar, start_s, end_s),
    }


def pool(hists: Sequence[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Sum counts over clips, then normalize."""
    return {f: normalize(sum((h[f] for h in hists), np.zeros_like(hists[0][f]))) for f in FEATURES} if hists else {}


def feature_vector(notes: Sequence[Note], bpm: float, beats_per_bar: int = 4) -> np.ndarray:
    """Fixed-length vector for classifiers: normalized histograms + a few scalar descriptors."""
    hs = feature_hists(notes, bpm, beats_per_bar)
    pitches = np.array([n.pitch for n in notes], dtype=float) if notes else np.zeros(1)
    beat = 60.0 / bpm
    durs = np.array([min(n.dur_s / beat, 4.0) for n in notes]) if notes else np.zeros(1)
    line = top_line(notes) if notes else []
    scalars = np.array([
        pitches.mean() / 127.0,
        pitches.std() / 24.0,
        (pitches.max() - pitches.min()) / 48.0,
        durs.mean() / 4.0,
        len(notes) / max(len(line), 1) / 4.0,  # polyphony: notes per onset group
    ])
    return np.concatenate([normalize(hs[f]) for f in FEATURES] + [scalars])


def windows(notes: Sequence[Note], bpm: float, bars: int, beats_per_bar: int = 4, min_notes: int = 8) -> list[tuple[float, list[Note]]]:
    """Non-overlapping windows of ``bars`` bars (start time, notes); sparse windows dropped."""
    if not notes:
        return []
    length = bars * beats_per_bar * 60.0 / bpm
    end = max(n.onset_s for n in notes)
    out = []
    t = 0.0
    while t < end:
        w = [n for n in notes if t <= n.onset_s < t + length]
        if len(w) >= min_notes:
            out.append((t, w))
        t += length
    return out
