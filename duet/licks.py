"""Mine "dropped licks": melodic motifs a player used in the Past but not in the Present.

Example::

    python -m duet.licks --participant P01

Method:

1. Monophonic top line per session: onsets within ``chord_window_s`` form one chord, of
   which only the highest note is kept.
2. Phrases are split at gaps longer than ``max_ioi_beats``.
3. A motif of L notes (``min_len..max_len``) is the tuple of its L-1 steps
   ``(interval_semitones, ioi_in_16ths)``, with IOIs quantized at the session's bpm, so
   motifs are transposition- and tempo-invariant.
4. Frequencies are counts per 1000 top-line notes in each period, and
   ``drop_score = freq_past / (freq_present + eps)``; motifs with fewer than
   ``min_past_count`` Past occurrences are discarded. With ``closed_only``, a motif is
   dropped when a one-step-longer motif containing it has the same Past count (it is
   only ever played as part of that longer lick).

Output ``data/licks/P01.json`` lists motifs sorted by ``drop_score`` with a playable
example (relative pitches, onsets and durations in beats) taken from a real Past occurrence.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from duet.config import LicksConfig, load_config, setup_logging
from duet.tokens import Note, sort_notes

log = logging.getLogger(__name__)

Motif = tuple[tuple[int, int], ...]


def top_line(notes: Sequence[Note], window_s: float = 0.03) -> list[Note]:
    """Monophonic top line: group onsets within ``window_s`` of the group's first onset, keep the highest pitch."""
    out: list[Note] = []
    group: list[Note] = []
    for n in sort_notes(notes):
        if group and n.onset_s - group[0].onset_s > window_s:
            out.append(max(group, key=lambda x: x.pitch))
            group = []
        group.append(n)
    if group:
        out.append(max(group, key=lambda x: x.pitch))
    return out


def phrases(line: Sequence[Note], bpm: float, max_ioi_beats: float) -> list[list[Note]]:
    """Split a top line at gaps longer than ``max_ioi_beats``."""
    beat = 60.0 / bpm
    out: list[list[Note]] = []
    cur: list[Note] = []
    for n in line:
        if cur and (n.onset_s - cur[-1].onset_s) > max_ioi_beats * beat:
            out.append(cur)
            cur = []
        cur.append(n)
    if cur:
        out.append(cur)
    return out


def steps(phrase: Sequence[Note], bpm: float, subdivisions: int = 4) -> list[tuple[int, int]]:
    """(interval, quantized IOI) between consecutive notes."""
    beat = 60.0 / bpm
    return [
        (b.pitch - a.pitch, int(round((b.onset_s - a.onset_s) / beat * subdivisions)))
        for a, b in zip(phrase[:-1], phrase[1:])
    ]


@dataclass
class Occurrence:
    session: str
    notes: list[Note]
    bpm: float


def extract_motifs(notes: Sequence[Note], bpm: float, cfg: LicksConfig, session: str = "") -> tuple[dict[Motif, list[Occurrence]], int]:
    """All motif occurrences in one session, plus the number of top-line notes."""
    line = top_line(notes, cfg.chord_window_s)
    occ: dict[Motif, list[Occurrence]] = defaultdict(list)
    for ph in phrases(line, bpm, cfg.max_ioi_beats):
        st = steps(ph, bpm, cfg.subdivisions_per_beat)
        for length in range(cfg.min_len, cfg.max_len + 1):
            for i in range(len(ph) - length + 1):
                motif = tuple(st[i : i + length - 1])
                occ[motif].append(Occurrence(session, list(ph[i : i + length]), bpm))
    return occ, len(line)


def playable_example(o: Occurrence) -> dict:
    """Relative pitches and onsets/durations in beats; durations clipped to the next onset."""
    beat = 60.0 / o.bpm
    first = o.notes[0]
    onsets = [(n.onset_s - first.onset_s) / beat for n in o.notes]
    durs = []
    for i, n in enumerate(o.notes):
        d = n.dur_s / beat
        limit = (onsets[i + 1] - onsets[i]) if i + 1 < len(o.notes) else 1.0
        durs.append(max(min(d, limit), 0.05))
    return {
        "pitches": [n.pitch - first.pitch for n in o.notes],
        "onsets_beats": [round(x, 3) for x in onsets],
        "durs_beats": [round(x, 3) for x in durs],
        "velocities": [n.velocity for n in o.notes],
        "source_session": o.session,
        "source_start_pitch": first.pitch,
    }


def mine_licks(past: Sequence[tuple[str, float, Sequence[Note]]], present: Sequence[tuple[str, float, Sequence[Note]]], cfg: LicksConfig) -> list[dict]:
    """Mine dropped licks. ``past``/``present`` are lists of ``(session_name, bpm, notes)``."""
    def collect(group):
        counts: Counter = Counter()
        examples: dict[Motif, Occurrence] = {}
        total = 0
        for name, bpm, notes in group:
            occ, n_line = extract_motifs(notes, bpm, cfg, name)
            total += n_line
            for m, lst in occ.items():
                counts[m] += len(lst)
                examples.setdefault(m, lst[0])
        return counts, examples, total

    past_counts, past_examples, past_total = collect(past)
    present_counts, _, present_total = collect(present)
    licks = []
    for motif, c in past_counts.items():
        if c < cfg.min_past_count:
            continue
        f_past = 1000.0 * c / max(past_total, 1)
        f_present = 1000.0 * present_counts.get(motif, 0) / max(present_total, 1)
        licks.append({
            "motif": [list(s) for s in motif],
            "length": len(motif) + 1,
            "past_count": c,
            "present_count": present_counts.get(motif, 0),
            "past_freq": round(f_past, 4),
            "present_freq": round(f_present, 4),
            "drop_score": round(f_past / (f_present + cfg.eps), 4),
            "example": playable_example(past_examples[motif]),
        })
    if cfg.closed_only:
        licks = closed_motifs(licks)
    licks.sort(key=lambda d: (-d["drop_score"], -d["length"], -d["past_count"]))
    return licks


def _contains(longer: Sequence, shorter: Sequence) -> bool:
    k = len(shorter)
    return any(list(longer[i : i + k]) == list(shorter) for i in range(len(longer) - k + 1))


def closed_motifs(licks: list[dict]) -> list[dict]:
    """Keep only *closed* motifs: drop one if a longer kept motif contains it with the same Past count
    (i.e. it never occurs in the Past without that extension)."""
    by_len: dict[int, list[dict]] = defaultdict(list)
    for d in licks:
        by_len[len(d["motif"])].append(d)
    out = []
    for d in licks:
        longer = by_len.get(len(d["motif"]) + 1, [])
        if not any(o["past_count"] == d["past_count"] and _contains(o["motif"], d["motif"]) for o in longer):
            out.append(d)
    return out


def format_table(licks: Sequence[dict], n: int = 10) -> str:
    lines = [f"{'#':>2} {'score':>7} {'past':>5} {'pres':>5}  motif (interval, ioi16)"]
    for i, d in enumerate(licks[:n]):
        motif = " ".join(f"({a:+d},{b})" for a, b in d["motif"])
        lines.append(f"{i + 1:>2} {d['drop_score']:>7.2f} {d['past_count']:>5} {d['present_count']:>5}  {motif}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- use at jam time


def load_licks(path: str | Path, min_score: float = 0.0, top_k: Optional[int] = None) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    licks = [d for d in json.loads(path.read_text())["licks"] if d["drop_score"] >= min_score]
    return licks[:top_k] if top_k else licks


def choose_lick(licks: Sequence[dict], rng: random.Random) -> Optional[dict]:
    """Sample a lick with probability proportional to its drop_score."""
    if not licks:
        return None
    return rng.choices(list(licks), weights=[max(d["drop_score"], 1e-6) for d in licks], k=1)[0]


def realize_lick(lick: dict, start_s: float, beat_s: float, anchor_pitch: int, pitch_range: Optional[Sequence[int]] = None, velocity: Optional[int] = None) -> Optional[list[Note]]:
    """Place a lick at ``start_s`` beginning near ``anchor_pitch``.

    The lick is shifted by octaves if needed to fit ``pitch_range`` (default: piano range).
    Returns ``None`` if it cannot fit.
    """
    lo, hi = (pitch_range or (21, 108))[:2]
    ex = lick["example"]
    rel = ex["pitches"]
    for octave in (0, -12, 12, -24, 24, -36, 36):
        base = anchor_pitch + octave
        if all(lo <= base + r <= hi for r in rel):
            break
    else:
        return None
    vels = ex.get("velocities") or [80] * len(rel)
    return [
        Note(start_s + on * beat_s, du * beat_s, base + r, int(velocity if velocity is not None else v))
        for r, on, du, v in zip(rel, ex["onsets_beats"], ex["durs_beats"], vels)
    ]


def main(argv: Optional[list[str]] = None) -> None:
    from duet.preprocess import PAST_TRAIN, PAST_VALID, PRESENT, load_processed_sessions

    parser = argparse.ArgumentParser(description="Mine dropped licks (Past-frequent, Present-rare motifs).")
    parser.add_argument("--participant", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--top", type=int, default=None, help="rows to print (default: config licks.top_n_print)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    cfg = load_config(args.config)

    sessions = load_processed_sessions(cfg.path("processed_dir"), args.participant)
    if not sessions:
        parser.error(f"no processed sessions for {args.participant}; run python -m duet.preprocess first")
    past = [(s.stem, s.bpm, s.notes) for s in sessions if s.period in (PAST_TRAIN, PAST_VALID)]
    present = [(s.stem, s.bpm, s.notes) for s in sessions if s.period == PRESENT]
    if not present:
        log.warning("No Present sessions: drop_score reduces to Past frequency")
    licks = mine_licks(past, present, cfg.licks)

    out = cfg.path("licks_dir") / f"{args.participant}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "participant": args.participant,
        "params": {k: getattr(cfg.licks, k) for k in cfg.licks.__dataclass_fields__},
        "n_past_sessions": len(past), "n_present_sessions": len(present),
        "licks": licks,
    }, indent=1))
    log.info("Saved %d licks to %s\n%s", len(licks), out, format_table(licks, args.top or cfg.licks.top_n_print))


if __name__ == "__main__":
    main()
