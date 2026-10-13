import datetime as dt
import json
from pathlib import Path

from anticipation import ops
from anticipation.config import MAX_DUR, MAX_NOTE, MAX_TIME
from anticipation.vocab import AUTOREGRESS, DUR_OFFSET, NOTE_OFFSET, REST, SEPARATOR, TIME_OFFSET

from duet.config import Config, PreprocessConfig
from duet.preprocess import (
    PAST_TRAIN,
    PAST_VALID,
    PRESENT,
    Session,
    apply_sustain,
    augment_transpositions,
    build_sequences,
    clean_notes,
    discover_sessions,
    load_processed_sessions,
    preprocess_participant,
    read_sequences,
    split_sessions,
)
from duet.tokens import Note

from .conftest import random_notes, write_session_midi


def test_sustain_extends_and_restrike_cuts():
    notes = [Note(0.0, 0.2, 60), Note(0.5, 0.2, 64), Note(1.0, 0.2, 60), Note(3.0, 0.2, 67)]
    pedal = [(0.1, 127), (2.0, 0)]
    out = apply_sustain(notes, pedal)
    assert abs(out[0].offset_s - 1.0) < 1e-9  # cut at re-strike of 60
    assert abs(out[1].offset_s - 2.0) < 1e-9  # held to pedal release
    assert abs(out[2].offset_s - 2.0) < 1e-9
    assert abs(out[3].offset_s - 3.2) < 1e-9  # no pedal


def test_sustain_pedal_never_released():
    out = apply_sustain([Note(0, 0.1, 60), Note(1, 0.5, 62)], [(0.0, 100)])
    assert out[0].offset_s == 1.5 and out[1].offset_s == 1.5


def test_clean_drops_short_trims_leading_silence():
    notes = [Note(2.0, 0.01, 60), Note(2.5, 0.3, 62), Note(3.0, 0.3, 64)]
    out = clean_notes(notes, [], PreprocessConfig())
    assert [n.pitch for n in out] == [62, 64]
    assert out[0].onset_s == 0.0 and abs(out[1].onset_s - 0.5) < 1e-9


def _sessions(dates):
    return [Session("P01", f"s{i}", Path(f"s{i}.mid"), d, 90.0) for i, d in enumerate(dates)]


def test_split_first_half_by_day():
    days = [dt.datetime(2026, 10, d, 15) for d in (1, 1, 3, 8, 10, 12, 20, 22, 24, 26)]
    sp = split_sessions(_sessions(days), valid_fraction=0.1, seed=0)
    past = sp[PAST_TRAIN] + sp[PAST_VALID]
    assert len(past) == 6 and len(sp[PRESENT]) == 4  # 9 distinct days -> first 5 days are Past
    assert max(s.datetime for s in past) < min(s.datetime for s in sp[PRESENT])
    assert len(sp[PAST_VALID]) == 1


def test_split_cutoff_and_single_day():
    days = [dt.datetime(2026, 10, d) for d in (1, 5, 9, 14)]
    sp = split_sessions(_sessions(days), cutoff_date="2026-10-09", valid_fraction=0.0)
    assert [s.stem for s in sp[PAST_TRAIN]] == ["s0", "s1"] and [s.stem for s in sp[PRESENT]] == ["s2", "s3"]
    one_day = [dt.datetime(2026, 10, 1, h) for h in (9, 10, 11)]
    sp = split_sessions(_sessions(one_day), valid_fraction=0.0)
    assert len(sp[PAST_TRAIN]) == 2 and len(sp[PRESENT]) == 1


def test_augment_transpositions_keeps_range():
    notes = [Note(0, 1, 23), Note(1, 1, 60)]
    aug = augment_transpositions(notes, -5, 6)
    assert len(aug) == 9  # -2..+6 (-3..-5 would go below 21)
    assert all(21 <= n.pitch <= 108 for t in aug for n in t)


def _check_sequence(seq, full=True):
    assert (len(seq) == 1024 if full else 4 <= len(seq) <= 1024) and len(seq) % 3 == 1 and seq[0] == AUTOREGRESS
    body = seq[1:]
    for tm, du, no in zip(body[0::3], body[1::3], body[2::3]):
        if no == SEPARATOR:
            assert tm == du == SEPARATOR
            continue
        assert TIME_OFFSET <= tm < TIME_OFFSET + MAX_TIME
        assert DUR_OFFSET <= du < DUR_OFFSET + MAX_DUR
        assert NOTE_OFFSET <= no < NOTE_OFFSET + MAX_NOTE or no == REST


def test_build_sequences_format():
    tracks = [random_notes(300, seed=s, step=0.2) for s in range(4)]  # 4 x 60 s, dense: full chunks
    seqs, dropped = build_sequences(tracks)
    assert dropped == 0 and len(seqs) >= 3
    for s in seqs[:-1]:
        _check_sequence(s)
    _check_sequence(seqs[-1], full=False)  # remainder
    # the first chunk starts at a separator and at time 0
    assert seqs[0][1:4] == [SEPARATOR] * 3
    # REST padding appears for silent gaps > 1 s
    gap = [random_notes(5, seed=9, step=0.2) + [n.shifted(10) for n in random_notes(400, seed=10, step=0.2)]]
    seqs2, _ = build_sequences(gap)
    assert REST in seqs2[0][3::3]


def test_build_sequences_short_split_is_kept():
    seqs, _ = build_sequences([random_notes(50, seed=0)])
    assert len(seqs) == 1 and seqs[0][0] == AUTOREGRESS and len(seqs[0]) == 1 + 3 + 3 * 50 + 3 * 0  # no gaps -> no REST
    assert build_sequences([random_notes(50, seed=0)], allow_short=False)[0] == []


def test_build_sequences_reference_mode_drops_overlong_chunks():
    sparse = [[Note(i * 1.5, 0.1, 60) for i in range(400)]]  # with REST padding: ~1.3 events/s -> 341 events span > 100 s
    seqs, dropped = build_sequences(sparse, tail_window=False, time_split=False)
    for s in seqs:
        _check_sequence(s)
    assert dropped >= 1


def test_build_sequences_time_split_keeps_sparse_playing():
    sparse = [[Note(i * 1.5, 0.1, 60 + i % 12) for i in range(400)], [Note(i * 0.2, 0.1, 50) for i in range(600)]]
    seqs, dropped = build_sequences(sparse)
    assert dropped == 0
    n_notes = 0
    for s in seqs:
        _check_sequence(s, full=False)
        assert ops.max_time(s[1:], seconds=False) < MAX_TIME
        n_notes += sum(1 for no in s[3::3] if no not in (REST, SEPARATOR))
    assert n_notes == 1000  # every note survives (each lands in exactly one chunk)
    assert any(len(s) == 1024 for s in seqs)  # dense track still yields full chunks


def test_preprocess_pipeline(tmp_path):
    cfg = Config()
    cfg.paths.raw_dir = str(tmp_path / "raw")
    cfg.paths.processed_dir = str(tmp_path / "processed")
    for i, day in enumerate([1, 3, 5, 15, 17, 19]):
        stem = f"2026-10-{day:02d}_1500_blues"
        path = write_session_midi(tmp_path / "raw" / "P01" / f"{stem}.mid", [n.shifted(1.0) for n in random_notes(500, seed=i, step=0.15)], pedal=[(5, 127), (6, 0)])
        path.with_suffix(".json").write_text(json.dumps({"datetime": f"2026-10-{day:02d}T15:00:00", "bpm": 100, "loop": "blues"}))
    sessions = discover_sessions(tmp_path / "raw", "P01")
    assert len(sessions) == 6 and sessions[0].bpm == 100
    summary = preprocess_participant(cfg, "P01")
    assert summary["n_train_sequences"] > 0 and summary["n_valid_sequences"] > 0
    for s in read_sequences(tmp_path / "processed" / "P01" / "train.txt"):
        _check_sequence(s, full=False)
    loaded = load_processed_sessions(tmp_path / "processed", "P01")
    assert len(loaded) == 6
    assert sum(s.period == PRESENT for s in loaded) == 3
    assert loaded[0].notes[0].onset_s == 0.0  # leading silence trimmed
