import csv
import datetime as dt
import json
import time

import mido
import pretty_midi

from duet.click import Grid, Metronome, sleep_until
from duet.midi_io import MockOutput, channel_index
from duet.record import Recorder, messages_to_midifile, save_session


def _performance():
    return [
        (-0.2, mido.Message("note_on", note=50, velocity=30)),  # during count-in: clipped to 0
        (0.5, mido.Message("note_on", note=60, velocity=100, channel=3)),
        (0.6, mido.Message("control_change", control=64, value=127)),
        (1.0, mido.Message("note_off", note=60, velocity=0)),
        (1.5, mido.Message("note_on", note=50, velocity=0)),
        (2.0, mido.Message("control_change", control=64, value=0)),
    ]


def test_messages_to_midifile_preserves_timing_velocity_pedal(tmp_path):
    mid = messages_to_midifile(_performance(), bpm=90)
    path = tmp_path / "x.mid"
    mid.save(str(path))
    pm = pretty_midi.PrettyMIDI(str(path))
    notes = sorted(pm.instruments[0].notes, key=lambda n: n.start)
    assert [(n.pitch, n.velocity) for n in notes] == [(50, 30), (60, 100)]
    assert abs(notes[1].start - 0.5) < 0.01 and abs(notes[1].end - 1.0) < 0.01
    cc = pm.instruments[0].control_changes
    assert [(c.number, c.value) for c in cc] == [(64, 127), (64, 0)]
    assert abs(cc[1].time - 2.0) < 0.01


def test_save_session_writes_files_and_csv(tmp_path):
    started = dt.datetime(2026, 10, 14, 15, 30)
    midi, side = save_session(tmp_path, "P01", "blues", 90, started, _performance(), "Test Keyboard")
    assert midi.name == "2026-10-14_1530_blues.mid" and midi.exists()
    meta = json.loads(side.read_text())
    assert meta["participant"] == "P01" and meta["bpm"] == 90 and meta["n_notes"] == 2 and meta["port"] == "Test Keyboard"
    midi2, _ = save_session(tmp_path, "P01", "blues", 90, started, _performance(), "Test Keyboard")
    assert midi2.name == "2026-10-14_1530_blues-1.mid"
    rows = list(csv.DictReader(open(tmp_path / "sessions.csv")))
    assert len(rows) == 2 and rows[0]["loop"] == "blues"


def test_recorder_filters_and_relativizes():
    clock_t = [10.0]
    rec = Recorder(clock=lambda: clock_t[0])
    rec.handle(mido.Message("note_on", note=60, velocity=80))
    clock_t[0] = 10.5
    rec.handle(mido.Message("clock"))  # ignored
    rec.handle(mido.Message("note_off", note=60))
    snap = rec.snapshot(t0=10.0)
    assert [(t, m.type) for t, m in snap] == [(0.0, "note_on"), (0.5, "note_off")]


def test_grid():
    g = Grid(bpm=120, beats_per_bar=4)
    assert g.beat_s == 0.5 and g.bar_s == 2.0
    assert g.next_beat(0.0) == 0.0
    assert g.next_beat(0.01) == 0.5
    assert g.next_beat(0.6, every=2) == 1.0
    assert abs(g.quantize(0.13) - 0.125) < 1e-9


def test_metronome_count_in_and_channel():
    out = MockOutput()
    m = Metronome(out, bpm=600, beats_per_bar=4, channel=channel_index(10), count_in_bars=1, note_length_s=0.01)
    t0 = m.start(time.perf_counter() + 0.4 + 0.05)
    sleep_until(t0 + 0.25)  # count-in (4 beats of 0.1 s) + ~3 beats
    m.stop()
    ons = [(t, msg) for t, msg in out.sent if msg.type == "note_on"]
    assert len(ons) >= 6
    assert all(msg.channel == 9 for _, msg in ons)
    assert ons[0][1].note == 76 and ons[1][1].note == 77
    beat0 = [t for t, msg in ons if abs(t - t0) < 0.02]
    assert beat0, "a click should land on t0"
    for (t, _), k in zip(ons, range(-4, 10)):
        assert abs(t - (t0 + k * 0.1)) < 0.01  # within 10 ms of the grid
