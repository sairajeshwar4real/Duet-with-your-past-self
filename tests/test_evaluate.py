import json
import random

import numpy as np
import pandas as pd
import pytest

from duet.config import Config
from duet.evaluate.features import (
    density_hist,
    feature_hists,
    feature_vector,
    interval_hist,
    ioi_hist,
    normalize,
    pitch_class_hist,
    pool,
    windows,
)
from duet.evaluate.latency import read_logs, summarize
from duet.evaluate.memorization import NgramIndex, interval_tokens
from duet.evaluate.style import kl_divergence, overlap_area
from duet.tokens import Note

from .conftest import write_session_midi


def test_histograms_known_values():
    bpm = 120.0  # 16th = 0.125 s
    notes = [Note(0.0, 0.1, 60), Note(0.125, 0.1, 62), Note(0.375, 0.1, 59), Note(0.375, 0.1, 48)]  # last is a chord
    pc = pitch_class_hist(notes)
    assert pc.sum() == 4 and pc[0] == 2 and pc[2] == 1 and pc[11] == 1
    iv = interval_hist(notes)
    assert iv.sum() == 2 and iv[12 + 2] == 1 and iv[12 - 3] == 1  # top line 60 -> 62 -> 59
    io = ioi_hist(notes, bpm)
    assert io[1] == 1 and io[2] == 1
    big = [Note(0, 0.1, 60), Note(0.1, 0.1, 90)]
    assert interval_hist(big)[-1] == 1  # clipped at +12
    dens = density_hist([Note(t * 0.25, 0.1, 60) for t in range(8)], bpm, start_s=0.0, end_s=4.0)  # 2 bars: 8 notes, 0 notes
    assert dens.sum() == 2 and dens[8 // 2] == 1 and dens[0] == 1


def test_normalize_pool_and_vector(melody):
    h = feature_hists(melody, 90)
    for v in h.values():
        assert abs(normalize(v).sum() - 1) < 1e-9
    pooled = pool([h, h])
    assert all(abs(pooled[f].sum() - 1) < 1e-9 for f in pooled)
    v = feature_vector(melody, 90)
    assert v.shape == (12 + 25 + 17 + 17 + 5,) and np.isfinite(v).all()
    assert len(windows(melody, 90, bars=2)) >= 2


def test_overlap_and_kl():
    p, q = np.array([1, 1, 0, 0.0]), np.array([0, 0, 1, 1.0])
    assert overlap_area(p, p) == pytest.approx(1.0) and overlap_area(p, q) == pytest.approx(0.0)
    assert overlap_area(np.array([3, 1.0]), np.array([1, 1.0])) == pytest.approx(0.75)
    assert kl_divergence(p, p) == pytest.approx(0.0, abs=1e-9)
    assert kl_divergence(p, q) > 1.0


def test_ngram_index_longest_copy():
    idx = NgramIndex([[1, 2, 3, 4, 5, 6], [7, 8, 9]])
    assert idx.longest_common([0, 2, 3, 4, 5, 0]) == 4
    assert idx.longest_common([9, 9, 9]) == 1
    assert idx.longest_common([42]) == 0
    assert idx.share_found([1, 2, 3, 9, 9], 2) == pytest.approx(0.5)
    toks = interval_tokens([Note(0, 0.1, 60), Note(0.125, 0.1, 64), Note(0.25, 0.1, 62)], 120, with_rhythm=True)
    assert toks == [(4, 1), (-2, 1)]


def test_latency_summary(tmp_path):
    path = tmp_path / "jam.jsonl"
    recs = [{"t": 0, "type": "session_start", "mode": "simultaneous", "condition": "base"}]
    recs += [{"t": i, "type": "generation", "gen_id": i, "latency_s": 0.1 * (i + 1), "first_note_latency_s": 0.05,
              "requested_at": i, "start_s": i + 0.5, "missed": i == 3, "n_notes": 5} for i in range(4)]
    path.write_text("\n".join(json.dumps(r) for r in recs))
    rows = summarize(read_logs([path]), by=["mode", "condition"])
    assert len(rows) == 1
    r = rows[0]
    assert r["generations"] == 4 and r["missed_rate"] == 0.25 and r["latency_max_s"] == pytest.approx(0.4)
    assert r["first_note_headroom_median_s"] == pytest.approx(0.45)


# --------------------------------------------------------------------------- end-to-end on synthetic players


def _player_sessions(tmp_path, participant, scale, seed, n_sessions=6, drift_scale=None):
    rng = random.Random(seed)
    for k in range(n_sessions):
        sc = drift_scale if (drift_scale and k >= n_sessions // 2) else scale
        notes, t = [], 0.5
        for _ in range(140):
            notes.append(Note(t, 0.2, 48 + rng.choice(sc) + 12 * rng.choice([0, 1, 1, 2]), rng.randint(60, 100)))
            t += rng.choice([0.25, 0.25, 0.5]) * (60 / 100)
        day = 1 + 3 * k
        path = write_session_midi(tmp_path / "raw" / participant / f"2026-10-{day:02d}_1500_blues.mid", notes, bpm=100)
        path.with_suffix(".json").write_text(json.dumps({"datetime": f"2026-10-{day:02d}T15:00:00", "bpm": 100}))


@pytest.fixture
def eval_cfg(tmp_path):
    from duet.preprocess import preprocess_participant

    cfg = Config()
    for name in ("raw_dir", "processed_dir", "results_dir", "licks_dir", "models_dir"):
        setattr(cfg.paths, name, str(tmp_path / name.replace("_dir", "")))
    cfg.evaluate.n_continuations = 6
    cfg.evaluate.window_bars = 2
    cfg.model.backend = "dummy"
    _player_sessions(tmp_path, "P01", [0, 3, 5, 7, 10], seed=1, drift_scale=[0, 2, 4, 7, 9])
    _player_sessions(tmp_path, "P02", [0, 1, 4, 6, 8, 11], seed=2)
    for p in ("P01", "P02"):
        preprocess_participant(cfg, p)
    return cfg


def test_style_classifier_memorization_pipeline(eval_cfg):
    from duet.evaluate import classifier, memorization, style

    cfg = eval_cfg
    clips = style.generate_clips(cfg, "P01", ["dummy"])
    assert set(clips) == {"real", "dummy"} and len(clips["dummy"]) == 6
    rows = style.analyse(cfg, "P01", ["dummy"])
    df = pd.DataFrame(rows)
    assert {"real", "dummy", "real_past"} <= set(df["source"])
    assert ((df["overlap"] >= 0) & (df["overlap"] <= 1)).all()
    out = cfg.path("results_dir") / "P01"
    assert (out / "style.csv").exists() and (out / "style_overlap.png").exists() and (out / "style_clips.csv").exists()
    # the synthetic player drifted from a minor-pentatonic to a major-pentatonic set; Past vs Present pitch classes differ
    drift = df[(df.source == "real_past") & (df.feature == "pitch_class")]["overlap"].iloc[0]
    assert drift < 0.9

    cv_rows, gen_rows = classifier.run(cfg, ["real", "dummy"])
    pid = [r for r in cv_rows if r["task"] == "player_id"]
    assert pid and all(r["accuracy"] > 0.8 for r in pid)  # distinct scales -> easy to tell apart
    assert any(r["task"] == "past_vs_present" for r in cv_rows)
    assert any(r["task"] == "player_id" and r["model"] == "real" for r in gen_rows)

    mem = memorization.run(cfg, "P01", ["real", "dummy"])
    assert mem and all(r["longest_copy"] >= 0 for r in mem)
