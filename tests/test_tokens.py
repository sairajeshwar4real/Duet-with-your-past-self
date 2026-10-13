from anticipation import ops
from anticipation.config import MAX_DUR
from anticipation.vocab import DUR_OFFSET, NOTE_OFFSET, REST, TIME_OFFSET

from duet.config import load_config
from duet.tokens import (
    Note,
    check_model_range,
    clip_durations,
    events_to_notes,
    notes_to_events,
    read_midi_notes,
    relativize,
    transpose,
    window,
    write_midi,
)


def test_round_trip_within_one_tick(melody):
    events = notes_to_events(melody)
    assert len(events) == 3 * len(melody)
    back = events_to_notes(events)
    assert len(back) == len(melody)
    for a, b in zip(back, melody):
        assert a.pitch == b.pitch
        assert abs(a.onset_s - b.onset_s) <= 0.005 + 1e-9
        assert abs(a.dur_s - b.dur_s) <= 0.005 + 1e-9


def test_round_trip_quantizes_to_10ms():
    notes = [Note(0.123456, 0.5004, 60, 90)]
    back = events_to_notes(notes_to_events(notes))[0]
    assert abs(back.onset_s - 0.12) < 1e-9 and abs(back.dur_s - 0.50) < 1e-9 and back.pitch == 60


def test_event_layout_and_instrument():
    ev = notes_to_events([Note(1.0, 0.25, 64)], instrument=0)
    assert ev == [TIME_OFFSET + 100, DUR_OFFSET + 25, NOTE_OFFSET + 64]
    ev2 = notes_to_events([Note(0.0, 0.1, 60)], instrument=2)
    assert ev2[2] == NOTE_OFFSET + 2 * 128 + 60
    assert events_to_notes(ev + ev2, instrument=0) == [Note(1.0, 0.25, 64)]


def test_duration_clamped():
    ev = notes_to_events([Note(0, 0.0, 60), Note(1, 30.0, 61)])
    assert ev[1] == DUR_OFFSET + 1
    assert ev[4] == DUR_OFFSET + MAX_DUR - 1


def test_rest_and_padding_are_ignored(melody):
    padded = ops.pad(notes_to_events(melody[:3] + [m.shifted(5) for m in melody[3:6]]))
    assert REST in padded[2::3]
    assert len(events_to_notes(padded)) == 6


def test_compatible_with_anticipation_ops(melody):
    ev = notes_to_events(melody)
    assert ops.min_time(ev, seconds=True) == melody[0].onset_s
    rel = ops.translate(ev, -ops.min_time(ev, seconds=False))
    assert events_to_notes(rel)[0].onset_s == 0.0


def test_transpose_range():
    notes = [Note(0, 1, 21), Note(1, 1, 100)]
    assert transpose(notes, 6) == [Note(0, 1, 27), Note(1, 1, 106)]
    assert transpose(notes, -1) is None
    assert transpose(notes, 9) is None


def test_window_relativize_clip():
    notes = [Note(t, 1.0, 60) for t in range(10)]
    w = window(notes, 3, 6)
    assert [n.onset_s for n in w] == [3, 4, 5]
    assert [n.onset_s for n in relativize(w, 3)] == [0, 1, 2]
    c = clip_durations(notes, 4.5)
    assert len(c) == 5 and c[-1].dur_s == 0.5


def test_check_model_range():
    check_model_range(notes_to_events([Note(99.0, 1, 60)]))
    try:
        check_model_range(notes_to_events([Note(100.0, 1, 60)]))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_midi_file_round_trip(tmp_path, melody):
    path = tmp_path / "x.mid"
    write_midi({"human": melody[:10], "ai": melody[10:20]}, path, bpm=90)
    back = read_midi_notes(path)
    assert len(back) == 20
    assert sorted(n.pitch for n in back) == sorted(n.pitch for n in melody[:20])
    assert back[0].velocity == sorted(melody[:20], key=lambda n: (n.onset_s, n.pitch))[0].velocity


def test_config_loads():
    cfg = load_config()
    assert cfg.tempo.bpm > 0
    assert cfg.model.base_model == "stanford-crfm/music-small-800k"
    assert cfg.jam.pitch_range == [36, 59]
    assert cfg.model.remi.n_layer > 0
