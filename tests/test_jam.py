"""Jam engine tests with a mock output port and the dummy backend (no hardware, no model)."""
import random
import statistics
import threading
import time

import mido

from duet.click import Grid, sleep_until
from duet.config import JamConfig
from duet.jam import FakePlayer, JamEngine, JsonlLogger, NoteBuffer, Scheduler
from duet.midi_io import MockOutput
from duet.model import DummyBackend
from duet.tokens import Note

LICK = {"motif": [[3, 2]] * 4, "drop_score": 5.0, "example": {"pitches": [0, 3, 5, 7, 10], "onsets_beats": [0, 0.5, 1, 1.5, 1.75], "durs_beats": [0.25] * 5}}


def _engine(mode="callresponse", bpm=240.0, licks=None, backend=None, **jc_kw):
    clock = time.perf_counter
    origin = clock() + 0.05
    out = MockOutput(clock)
    sched = Scheduler(out, clock, origin)
    jc = JamConfig(**{"gap_beats": 1.0, "response_bars": 1, "lick_prob": 0.0, "hop_beats": 2, "lookahead_beats": 4, "latency_margin_s": 0.02, **jc_kw})
    logger = JsonlLogger(None, lambda: clock() - origin)
    eng = JamEngine(backend or DummyBackend(bpm, density=1.0), jc, Grid(bpm, 4), sched, logger, mode, licks, random.Random(0))
    return eng, out


def _types(eng, t):
    return [r for r in eng.log.records if r["type"] == t]


def test_scheduler_timing_with_mock_port():
    clock = time.perf_counter
    out = MockOutput(clock)
    origin = clock()
    s = Scheduler(out, clock, origin)
    s.start()
    times = [0.05 + 0.015 * i for i in range(30)]
    for i, t in enumerate(times):
        s.schedule(Note(t, 0.01, 60 + i % 12, 90))
    sleep_until(origin + times[-1] + 0.1)
    s.stop()
    ons = [(t - origin, m) for t, m in out.sent if m.type == "note_on"]
    assert len(ons) == 30
    errors = [abs(sent - want) for (sent, _), want in zip(ons, times)]
    assert statistics.median(errors) < 0.002, errors
    assert max(errors) < 0.02, errors
    assert sum(1 for _, m in out.sent if m.type == "note_off") == 30
    assert all(r["off"] is not None for r in s.performed)


def test_scheduler_cancel_and_retrigger():
    clock = time.perf_counter
    out = MockOutput(clock)
    origin = clock()
    s = Scheduler(out, clock, origin)
    s.start()
    s.schedule(Note(0.02, 0.2, 60), tag="a")
    s.schedule(Note(0.06, 0.05, 60), tag="a")  # re-trigger while sounding
    s.schedule(Note(0.3, 0.05, 62), tag="b")
    s.schedule(Note(0.3, 0.05, 64), tag="a")
    time.sleep(0.1)
    assert s.cancel_from(0.2, tag="a") == 1
    sleep_until(origin + 0.5)
    s.stop()
    seq = [(m.type, m.note) for _, m in out.sent]
    assert ("note_on", 64) not in seq and ("note_on", 62) in seq
    # the first 60 is released before being re-struck, and every note_on gets a note_off
    assert seq[:3] == [("note_on", 60), ("note_off", 60), ("note_on", 60)]
    assert sum(1 for k, _ in seq if k == "note_on") == sum(1 for k, _ in seq if k == "note_off")


def test_note_buffer_snapshot_and_held_notes():
    b = NoteBuffer()
    b.note_on(60, 80, 1.0)
    b.note_on(64, 90, 1.1)
    b.note_off(60, 1.5)
    snap = b.snapshot(2.0)
    assert [(n.pitch, round(n.dur_s, 3)) for n in snap] == [(60, 0.5), (64, 0.9)]
    assert b.keys_down() == 1 and b.last_human_off < 0
    b.note_off(64, 2.1)
    assert b.last_human_off == 2.1 and b.recent_velocity() == 85
    b.add_ai([Note(3.0, 0.1, 50), Note(4.0, 0.1, 52)])
    assert b.remove_ai_from(3.5) == 1


def _run(eng, seconds, player=None):
    eng.sched.start()
    th = threading.Thread(target=eng.run, daemon=True)
    th.start()
    if player:
        player.start()
    sleep_until(eng.sched.origin + seconds)
    eng.stop_event.set()
    th.join(2)
    eng.sched.stop()


def test_callresponse_answers_after_gap_on_the_beat():
    eng, out = _engine("callresponse", bpm=240.0)  # beat = 0.25 s, 1-bar answers
    phrase = [Note(0.1 + 0.1 * i, 0.08, 60 + i, 80) for i in range(5)]
    _run(eng, 2.2, FakePlayer(eng, phrase))
    gens = _types(eng, "generation")
    assert len(gens) == 1, gens
    g = gens[0]
    last_off = max(n.offset_s for n in phrase)
    assert g["requested_at"] >= last_off + 0.25 - 0.02  # waited gap_beats of silence
    assert abs(g["start_s"] / 0.25 - round(g["start_s"] / 0.25)) < 1e-6  # starts on a beat
    assert abs(g["end_s"] - g["start_s"] - 1.0) < 1e-6
    performed = eng.sched.performed
    assert performed and all(p["on"] >= g["start_s"] - 0.003 for p in performed)
    assert len(_types(eng, "human_note")) == 5


def test_callresponse_polite_stop():
    eng, out = _engine("callresponse", bpm=240.0, response_bars=2)  # 2 s answer
    phrase = [Note(0.1 + 0.1 * i, 0.08, 60 + i, 80) for i in range(4)]
    interrupt = [Note(1.4, 0.1, 72, 80)]  # human comes back during the answer
    _run(eng, 1.8, FakePlayer(eng, phrase + interrupt))
    assert _types(eng, "polite_stop")
    assert all(p["on"] < 1.4 + 0.01 for p in eng.sched.performed)


def test_simultaneous_hop_and_missed_deadline():
    eng, _ = _engine("simultaneous", bpm=120.0, pitch_range=[36, 59])
    eng.sched.start()
    for n in [Note(0.0, 0.2, 64), Note(0.25, 0.2, 67)]:
        eng.buf.note_on(n.pitch, 80, n.onset_s)
        eng.buf.note_off(n.pitch, n.offset_s)
    assert eng.hop_once()
    g = _types(eng, "generation")[-1]
    assert not g["missed"] and abs(g["end_s"] - g["start_s"] - 2.0) < 1e-6
    assert eng.sched.pending() > 0
    assert all(36 <= n.pitch <= 59 for n in eng.buf.ai)

    eng.backend = DummyBackend(120.0, density=1.0, latency_s=0.2)  # too slow for the 1-beat deadline
    assert not eng.hop_once()
    assert _types(eng, "missed_deadline")
    eng.stop_event.set()
    eng.sched.stop()


def test_lick_injection_is_logged_and_played_first():
    eng, _ = _engine("callresponse", bpm=240.0, licks=[LICK], lick_prob=1.0)
    eng.sched.start()
    eng.buf.note_on(62, 80, 0.0)
    eng.buf.note_off(62, 0.1)
    eng.respond_once()
    inj = _types(eng, "injection")
    assert len(inj) == 1 and inj[0]["anchor"] == 62
    lick_notes = [r for r in _types(eng, "ai_note") if r["source"] == "lick"]
    model_notes = [r for r in _types(eng, "ai_note") if r["source"] == "model"]
    assert [r["pitch"] for r in lick_notes] == [62, 65, 67, 69, 72]
    assert lick_notes[0]["onset_s"] == _types(eng, "generation")[0]["start_s"]
    assert all(m["onset_s"] > lick_notes[-1]["onset_s"] for m in model_notes)
    eng.change_lick_prob(-0.05)
    assert eng.state.lick_prob == 0.95
    eng.toggle_pause()
    assert eng.state.paused and eng.sched.pending() == 0
    eng.sched.stop()
