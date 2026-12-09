"""Sanity tests: synthetic data, a tiny random GPT-2 and a mock MIDI port (no keyboard, no model download).

    python -m pytest -q test_duet.py
"""
import datetime as dt
import json
import random
import statistics
import threading
import time

import mido
import numpy as np
import pandas as pd
import pytest
import torch
from anticipation import ops
from anticipation.config import MAX_TIME
from anticipation.vocab import AUTOREGRESS, NOTE_OFFSET, REST, SEPARATOR, TIME_OFFSET, VOCAB_SIZE

import duet as d
import evaluate as ev
from duet import Note


def melody(n=50, seed=0, step=0.25, lo=48, hi=84):
    rng = random.Random(seed)
    return [Note(i * step, step * 0.9, rng.randint(lo, hi), rng.randint(40, 110)) for i in range(n)]


def write_session(path, notes, day, bpm=100, pedal=()):
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    inst = pretty_midi.Instrument(program=0)
    inst.notes = [pretty_midi.Note(velocity=n.velocity, pitch=n.pitch, start=n.onset_s, end=n.offset_s) for n in notes]
    inst.control_changes = [pretty_midi.ControlChange(64, v, t) for t, v in pedal]
    pm.instruments.append(inst)
    path.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(path))
    path.with_suffix(".json").write_text(json.dumps({"datetime": f"2026-10-{day:02d}T15:00:00", "bpm": bpm}))


@pytest.fixture
def cfg(tmp_path):
    c = d.load_config()
    for k in vars(c.paths):
        setattr(c.paths, k, str(tmp_path / k))
    return c


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("tiny")
    GPT2LMHeadModel(GPT2Config(vocab_size=VOCAB_SIZE, n_positions=1024, n_embd=32, n_layer=2, n_head=2)).save_pretrained(str(path))
    return path


# --------------------------------------------------------------------------- tokens, preprocessing, licks


def test_token_roundtrip_and_transpose():
    notes = melody(20)
    back = d.events_to_notes(d.notes_to_events(notes))
    assert [(round(a.onset_s, 2), a.pitch) for a in d.sort_notes(notes)] == [(round(b.onset_s, 2), b.pitch) for b in back]
    assert d.transpose([Note(0, 1, 23)], -5) is None and d.transpose([Note(0, 1, 60)], 2)[0].pitch == 62


def test_sustain_and_split():
    out = d.apply_sustain([Note(0, 0.2, 60), Note(0.5, 0.2, 64), Note(1.0, 0.2, 60), Note(3, 0.2, 67)], [(0.1, 127), (2.0, 0)])
    assert [round(n.offset_s, 6) for n in out] == [1.0, 2.0, 2.0, 3.2]
    ss = [d.Session("P", f"s{i}", None, dt.datetime(2026, 10, day, 15), 90.0) for i, day in enumerate((1, 1, 3, 8, 10, 12, 20, 22, 24, 26))]
    sp = d.split_sessions(ss, valid_fraction=0.1)
    assert len(sp[d.PAST_TRAIN]) + len(sp[d.PAST_VALID]) == 6 and len(sp[d.PRESENT]) == 4 and len(sp[d.PAST_VALID]) == 1
    sp = d.split_sessions(ss, cutoff_date="2026-10-09", valid_fraction=0)
    assert len(sp[d.PAST_TRAIN]) == 4


def test_build_sequences_keeps_every_note_and_format():
    tracks = [[Note(i * 1.5, 0.1, 60 + i % 12) for i in range(400)], [Note(i * 0.2, 0.1, 50) for i in range(600)]]
    seqs, dropped = d.build_sequences(tracks)
    assert dropped == 0 and any(len(s) == 1024 for s in seqs)
    assert sum(1 for s in seqs for n in s[3::3] if n not in (REST, SEPARATOR)) == 1000
    for s in seqs:
        assert s[0] == AUTOREGRESS and len(s) % 3 == 1 and ops.max_time(s[1:], seconds=False) < MAX_TIME


def test_preprocess_pipeline(cfg):
    for i, day in enumerate([1, 3, 5, 15, 17, 19]):
        write_session(cfg.path("raw_dir") / "P01" / f"2026-10-{day:02d}_1500_blues.mid", [n.shifted(1) for n in melody(500, i, 0.15)], day, pedal=[(5, 127), (6, 0)])
    summary = d.preprocess_participant(cfg, "P01")
    assert summary["n_train_sequences"] > 0 and summary["n_valid_sequences"] > 0
    loaded = d.load_processed_sessions(cfg.path("processed_dir"), "P01")
    assert len(loaded) == 6 and sum(s.period == d.PRESENT for s in loaded) == 3 and loaded[0].notes[0].onset_s == 0.0


def test_planted_lick_is_found_and_realized():
    planted = [(0, 0), (3, 2), (5, 4), (7, 6), (10, 7)]

    def session(seed, plants):
        rng, notes, t = random.Random(seed), [], 0.0
        for k in range(plants + 6):
            for _ in range(12):
                notes.append(Note(t, 0.2, rng.randint(40, 90), 70))
                t += rng.choice([1, 2, 3]) * 0.125
            t += 1.0
            if k < plants:
                base = rng.randint(50, 70)
                notes += [Note(t + s * 0.125, 0.1, base + p, 90) for p, s in planted] + [Note(t, 0.1, base - 12, 60)]
                t += 1.5
        return notes

    licks = d.mine_licks([(f"p{i}", 120.0, session(i, 3)) for i in range(3)], [(f"q{i}", 120.0, session(100 + i, 0)) for i in range(3)], d.load_config().licks)
    assert licks[0]["motif"] == [[3, 2], [2, 2], [2, 2], [3, 1]] and licks[0]["past_count"] == 9 and licks[0]["present_count"] == 0
    notes = d.realize_lick(licks[0], 10.0, 0.5, 60, pitch_range=[36, 59])
    assert notes[0].pitch == 48 and notes[0].onset_s == 10.0 and all(36 <= n.pitch <= 59 for n in notes)


# --------------------------------------------------------------------------- model


def test_sampler_masks_cache_and_backend(tiny):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(str(tiny)).eval()
    prompt = ops.pad(d.notes_to_events(melody(20, 3, 0.5)), 1000)
    outs = []
    for cache in (True, False):
        new, st = d.sample_events(model, prompt, 1000, 9900, top_p=0.9, pitch_range=(40, 45), generator=torch.Generator().manual_seed(7), use_cache=cache)
        assert all(1000 <= t - TIME_OFFSET < 9900 for t in new[0::3])
        assert all(n == REST or NOTE_OFFSET + 40 <= n <= NOTE_OFFSET + 45 for n in new[2::3])
        outs.append(new)
    assert outs[0] == outs[1]  # KV cache gives the same samples as full recompute
    backend = d.AnticipationBackend(model, history_s=20.0)
    hist = [n.shifted(100.0) for n in melody(40, 8)]
    out = next(o for seed in range(10) if (o := backend.continue_notes(hist, 110.0, 185.0, top_p=1.0, pitch_range=(50, 60), seed=seed)))
    assert all(110 <= n.onset_s < 185 and 50 <= n.pitch <= 60 for n in out) and backend.last_stats["window_start_s"] == 90.0
    with pytest.raises(ValueError):
        backend.continue_notes(hist, 110.0, 200.0)


def test_finetune_lora_runs(cfg, tiny):
    for i, day in enumerate([1, 3, 5, 15]):
        write_session(cfg.path("raw_dir") / "P01" / f"2026-10-{day:02d}_1500_blues.mid", melody(300, i, 0.15), day)
    d.preprocess_participant(cfg, "P01")
    cfg.model.base_model, cfg.model.device = str(tiny), "cpu"
    m = d.finetune(cfg, "P01", lora=True, max_steps=2)
    assert m["global_step"] == 2 and (cfg.path("models_dir") / "P01" / "adapter_config.json").exists()
    assert isinstance(d.load_backend("personal", cfg, "P01"), d.AnticipationBackend)


# --------------------------------------------------------------------------- record & jam


def test_record_save_session(tmp_path):
    timed = [(-0.2, mido.Message("note_on", note=50, velocity=30)), (0.5, mido.Message("note_on", note=60, velocity=100)),
             (1.0, mido.Message("note_off", note=60)), (1.5, mido.Message("note_off", note=50))]
    midi, side = d.save_session(tmp_path, "P01", "blues", 90.0, dt.datetime(2026, 12, 2, 15, 30), timed, "MidiKeys")
    assert midi.name == "2026-12-02_1530_blues.mid" and json.loads(side.read_text())["n_notes"] == 2
    assert len(d.read_midi(midi)) == 2 and (tmp_path / "sessions.csv").exists()
    assert d.save_session(tmp_path, "P01", "blues", 90.0, dt.datetime(2026, 12, 2, 15, 30), timed, "x")[0].name.endswith("-1.mid")  # never overwrites


def engine(mode="callresponse", bpm=240.0, licks=None, **kw):
    clock = time.perf_counter
    origin = clock() + 0.05
    jc = d.load_config().jam
    for k, v in {"gap_beats": 1.0, "response_bars": 1, "lick_prob": 0.0, "latency_margin_s": 0.02, **kw}.items():
        setattr(jc, k, v)
    sched = d.Scheduler(d.MockOutput(clock), clock, origin)
    return d.JamEngine(d.DummyBackend(bpm, density=1.0), jc, d.Grid(bpm), sched, d.JsonlLogger(None, lambda: clock() - origin), mode, licks, random.Random(0))


def recs(e, t):
    return [r for r in e.log.records if r["type"] == t]


def test_scheduler_timing():
    clock, out = time.perf_counter, d.MockOutput()
    origin = clock()
    s = d.Scheduler(out, clock, origin)
    s.start()
    times = [0.05 + 0.015 * i for i in range(30)]
    for i, t in enumerate(times):
        s.schedule(Note(t, 0.01, 60 + i % 12, 90))
    d.sleep_until(origin + times[-1] + 0.1)
    s.stop()
    errs = [abs(t - origin - want) for (t, m), want in zip([x for x in out.sent if x[1].type == "note_on"], times)]
    assert len(errs) == 30 and statistics.median(errs) < 0.002 and max(errs) < 0.02


def test_callresponse_answers_on_the_beat_and_polite_stop():
    e = engine()
    phrase = [Note(0.1 + 0.1 * i, 0.08, 60 + i, 80) for i in range(5)]
    e.sched.start()
    th = threading.Thread(target=e.run, daemon=True)
    th.start()
    d.FakePlayer(e, phrase).start()
    d.sleep_until(e.sched.origin + 2.2)
    e.stop_event.set()
    th.join(2)
    e.sched.stop()
    g = recs(e, "generation")
    assert len(g) == 1 and g[0]["requested_at"] >= 0.58 - 0.02 and abs(g[0]["start_s"] / 0.25 - round(g[0]["start_s"] / 0.25)) < 1e-6
    assert e.sched.performed and len(recs(e, "human_note")) == 5

    e2 = engine(response_bars=2)
    e2.sched.start()
    th = threading.Thread(target=e2.run, daemon=True)
    th.start()
    d.FakePlayer(e2, phrase[:4] + [Note(1.4, 0.1, 72, 80)]).start()
    d.sleep_until(e2.sched.origin + 1.8)
    e2.stop_event.set()
    th.join(2)
    e2.sched.stop()
    assert recs(e2, "polite_stop") and all(p["on"] < 1.41 for p in e2.sched.performed)


def test_simultaneous_hop_and_lick_injection():
    e = engine("simultaneous", bpm=120.0, pitch_range=[36, 59], lookahead_beats=4)
    e.sched.start()
    e.buf.note_on(64, 80, 0.0)
    e.buf.note_off(64, 0.2)
    assert e.hop_once() and all(36 <= n.pitch <= 59 for n in e.buf.ai)
    e.backend = d.DummyBackend(120.0, latency_s=0.2)  # too slow for the deadline
    assert not e.hop_once() and recs(e, "missed_deadline")
    e.sched.stop()
    lick = {"motif": [[3, 2]] * 4, "drop_score": 5.0, "example": {"pitches": [0, 3, 5, 7, 10], "onsets_beats": [0, 0.5, 1, 1.5, 1.75], "durs_beats": [0.25] * 5}}
    e = engine(licks=[lick], lick_prob=1.0)
    e.sched.start()
    e.buf.note_on(62, 80, 0.0)
    e.buf.note_off(62, 0.1)
    e.respond_once()
    assert [r["pitch"] for r in recs(e, "ai_note") if r["source"] == "lick"] == [62, 65, 67, 69, 72] and len(recs(e, "injection")) == 1
    e.sched.stop()


# --------------------------------------------------------------------------- evaluation


def test_features_and_metrics():
    h = ev.feature_hists([Note(0.0, 0.1, 60), Note(0.125, 0.1, 62), Note(0.375, 0.1, 59), Note(0.375, 0.1, 48)], 120.0)
    assert h["pitch_class"][0] == 2 and h["interval"][14] == 1 and h["interval"][9] == 1 and h["ioi"][1] == 1 and h["ioi"][2] == 1
    assert ev.feature_vector(melody(60), 90).shape == (76,)
    p, q = np.array([1, 1, 0, 0.0]), np.array([0, 0, 1, 1.0])
    assert ev.overlap_area(p, p) == pytest.approx(1) and ev.overlap_area(p, q) == pytest.approx(0) and ev.kl_divergence(p, q) > 1
    idx = ev.NgramIndex([[1, 2, 3, 4, 5, 6], [7, 8, 9]])
    assert idx.longest_common([0, 2, 3, 4, 5, 0]) == 4 and idx.share_found([1, 2, 3, 9, 9], 2) == pytest.approx(0.5)


def test_evaluation_pipeline_on_synthetic_players(cfg):
    for p, scale, drift, seed in (("P01", [0, 3, 5, 7, 10], [0, 2, 4, 7, 9], 1), ("P02", [0, 1, 4, 6, 8, 11], None, 2)):
        rng = random.Random(seed)
        for k in range(6):
            sc, notes, t = (drift if drift and k >= 3 else scale), [], 0.5
            for _ in range(140):
                notes.append(Note(t, 0.2, 48 + rng.choice(sc) + 12 * rng.choice([0, 1, 1, 2]), rng.randint(60, 100)))
                t += rng.choice([0.25, 0.25, 0.5]) * 0.6
            write_session(cfg.path("raw_dir") / p / f"2026-10-{1 + 3 * k:02d}_1500_blues.mid", notes, 1 + 3 * k)
        d.preprocess_participant(cfg, p)
    cfg.evaluate.n_continuations, cfg.evaluate.window_bars, cfg.model.backend = 6, 2, "dummy"
    ev.generate_clips(cfg, "P01", ["dummy"])
    df = ev.style(cfg, "P01", ["dummy"])
    assert {"real", "dummy", "real_past"} <= set(df["source"]) and df["overlap"].between(0, 1).all()
    assert df[(df.source == "real_past") & (df.feature == "pitch_class")]["overlap"].iloc[0] < 0.9  # the synthetic player drifted
    cv, gen = ev.classifier(cfg, ["real", "dummy"])
    assert (cv[cv.task == "player_id"]["accuracy"] > 0.8).all() and "past_vs_present" in set(cv["task"])
    assert len(ev.memorization(cfg, "P01", ["real", "dummy"]))


def test_latency_and_study(tmp_path):
    path = tmp_path / "jam.jsonl"
    rows = [{"t": 0, "type": "session_start", "mode": "simultaneous", "condition": "base"}] + [
        {"t": i, "type": "generation", "latency_s": 0.1 * (i + 1), "first_note_latency_s": 0.05, "requested_at": i, "start_s": i + 0.5, "missed": i == 3, "n_notes": 5}
        for i in range(4)]
    path.write_text("\n".join(map(json.dumps, rows)))
    r = ev.latency(ev.read_logs([path]), ["mode", "condition"]).iloc[0]
    assert r["generations"] == 4 and r["missed_rate"] == 0.25 and r["first_note_headroom_median_s"] == pytest.approx(0.45)
    data = [{"participant": f"P{p}", "partner_code": c, "condition": cond, "enjoyment": 4 + (cond == "personal") + p % 2, "felt_like_me": 3 + 2 * (cond == "personal"),
             "guessed_self": "A"} for p in range(1, 6) for c, cond in (("A", "personal"), ("B", "base"), ("C", "other"))]
    pd.DataFrame(data).to_csv(tmp_path / "q.csv", index=False)
    res = ev.study(tmp_path / "q.csv", tmp_path / "study")
    assert res["recognition_summary"]["correct"] == 5 and (tmp_path / "study" / "items.png").exists()
