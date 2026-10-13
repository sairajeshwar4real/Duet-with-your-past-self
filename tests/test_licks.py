import random

from duet.config import LicksConfig
from duet.licks import choose_lick, extract_motifs, mine_licks, realize_lick, top_line
from duet.tokens import Note

BPM = 120.0
BEAT = 0.5
PLANTED = [(0, 0), (3, 2), (5, 4), (7, 6), (10, 7)]  # (rel pitch, onset in 16ths): minor-pentatonic run


def _random_phrase(rng, t, n):
    notes = []
    for _ in range(n):
        notes.append(Note(t, 0.2, rng.randint(40, 90), 70))
        t += rng.choice([1, 2, 3]) * BEAT / 4
    return notes, t


def _session(seed, plant_times):
    rng = random.Random(seed)
    notes, t = [], 0.0
    for k in range(plant_times + 6):
        ph, t = _random_phrase(rng, t, 12)
        notes += ph
        t += 2 * BEAT
        if k < plant_times:
            base = rng.randint(50, 70)
            notes += [Note(t + s * BEAT / 4, 0.1, base + p, 90) for p, s in PLANTED]
            notes.append(Note(t, 0.1, base - 12, 60))  # a lower chord tone: must be removed by top_line
            t += 3 * BEAT
    return notes


def test_top_line_keeps_highest_of_chord():
    notes = [Note(0.0, 1, 60), Note(0.01, 1, 67), Note(0.02, 1, 64), Note(0.5, 1, 62)]
    assert [n.pitch for n in top_line(notes, 0.03)] == [67, 62]


def test_motif_extraction_quantizes():
    notes = [Note(i * BEAT / 4 + (0.004 if i % 2 else 0), 0.1, 60 + i) for i in range(4)]
    occ, n = extract_motifs(notes, BPM, LicksConfig(min_len=4, max_len=4))
    assert n == 4
    assert list(occ) == [((1, 1), (1, 1), (1, 1))]


def test_planted_motif_has_top_drop_score():
    cfg = LicksConfig()
    past = [(f"p{i}", BPM, _session(i, plant_times=3)) for i in range(3)]
    present = [(f"q{i}", BPM, _session(100 + i, plant_times=0)) for i in range(3)]
    licks = mine_licks(past, present, cfg)
    planted_steps = [[b[0] - a[0], b[1] - a[1]] for a, b in zip(PLANTED[:-1], PLANTED[1:])]
    top = licks[0]
    assert top["motif"] == planted_steps
    assert top["past_count"] == 9 and top["present_count"] == 0
    # its 4- and 5-note sub-motifs never occur without the full lick: closed-pattern filtering removes them
    assert not any(d["length"] < 5 and _sub(d["motif"], planted_steps) and d["past_count"] == 9 for d in licks)
    open_licks = mine_licks(past, present, LicksConfig(closed_only=False))
    assert any(d["length"] == 4 and _sub(d["motif"], planted_steps) for d in open_licks[:10])
    ex = top["example"]
    assert ex["pitches"] == [p for p, _ in PLANTED]
    assert ex["onsets_beats"] == [s / 4 for _, s in PLANTED]


def _sub(short, long):
    return any(long[i : i + len(short)] == short for i in range(len(long) - len(short) + 1))


def test_realize_lick_fits_range_and_anchor():
    lick = {"drop_score": 3.0, "example": {"pitches": [0, 3, 5, 7, 10], "onsets_beats": [0, 0.5, 1, 1.5, 1.75], "durs_beats": [0.5] * 5}}
    notes = realize_lick(lick, 10.0, 0.5, anchor_pitch=60)
    assert notes[0].pitch == 60 and notes[0].onset_s == 10.0 and abs(notes[-1].onset_s - 10.875) < 1e-9
    low = realize_lick(lick, 0.0, 0.5, anchor_pitch=60, pitch_range=[36, 59])
    assert low[0].pitch == 48 and all(36 <= n.pitch <= 59 for n in low)
    assert realize_lick(lick, 0.0, 0.5, 60, pitch_range=[60, 62]) is None
    assert choose_lick([lick], random.Random(0)) is lick
    assert choose_lick([], random.Random(0)) is None
