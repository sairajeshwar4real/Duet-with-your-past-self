from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd

from duet import PAST_TRAIN, PAST_VALID, PRESENT, Note, list_participants, load_backend, load_config, load_processed_sessions, setup_logging, top_line, write_midi

log = logging.getLogger("evaluate")
FEATURES = ("pitch_class", "interval", "ioi", "density")
BINS = {"pitch_class": ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"], "interval": [str(i) for i in range(-12, 13)],
        "ioi": [str(i) for i in range(17)], "density": [str(i) for i in range(0, 33, 2)]}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


# =========================================================================== features


def normalize(h: np.ndarray) -> np.ndarray:
    return h / h.sum() if h.sum() > 0 else h.astype(float)


def feature_hists(notes, bpm: float, bpb: int = 4, start_s=None, end_s=None) -> dict[str, np.ndarray]:
    """Raw-count histograms: pitch class (12), top-line interval (25, ±12), top-line IOI in 16ths (17), notes per bar (17, bins of 2)."""
    line, h = top_line(notes), {f: np.zeros(len(BINS[f])) for f in FEATURES}
    for n in notes:
        h["pitch_class"][n.pitch % 12] += 1
    for a, b in zip(line, line[1:]):
        h["interval"][int(np.clip(b.pitch - a.pitch, -12, 12)) + 12] += 1
        h["ioi"][int(np.clip(round((b.onset_s - a.onset_s) / (15.0 / bpm)), 0, 16))] += 1
    if notes or (start_s is not None and end_s is not None):
        bar = 60.0 / bpm * bpb
        t0 = min(n.onset_s for n in notes) if start_s is None else start_s
        t1 = max(n.onset_s for n in notes) + 1e-9 if end_s is None else end_s
        counts = np.zeros(max(1, int(np.ceil((t1 - t0) / bar - 1e-9))))
        for n in notes:
            if 0 <= (k := int((n.onset_s - t0) // bar)) < len(counts):
                counts[k] += 1
        for c in counts:
            h["density"][int(min(c, 32) // 2)] += 1
    return h


def pool(hists) -> dict:
    """Sum counts over clips, then normalize."""
    return {f: normalize(sum(h[f] for h in hists)) for f in FEATURES} if hists else {}


def feature_vector(notes, bpm: float, bpb: int = 4) -> np.ndarray:
    """Normalized histograms + pitch mean/sd/range, mean duration and polyphony (76 dims)."""
    hs = feature_hists(notes, bpm, bpb)
    p = np.array([n.pitch for n in notes], dtype=float) if notes else np.zeros(1)
    d = np.array([min(n.dur_s * bpm / 60.0, 4.0) for n in notes]) if notes else np.zeros(1)
    scalars = [p.mean() / 127, p.std() / 24, (p.max() - p.min()) / 48, d.mean() / 4, len(notes) / max(len(top_line(notes)), 1) / 4]
    return np.concatenate([normalize(hs[f]) for f in FEATURES] + [np.array(scalars)])


def windows(notes, bpm: float, bars: int, bpb: int = 4, min_notes: int = 8) -> list[list[Note]]:
    """Non-overlapping windows of `bars` bars; sparse windows dropped."""
    if not notes:
        return []
    L, end = bars * bpb * 60.0 / bpm, max(n.onset_s for n in notes)
    out = [[n for n in notes if t <= n.onset_s < t + L] for t in np.arange(0.0, end, L)]
    return [w for w in out if len(w) >= min_notes]


def overlap_area(p, q) -> float:
    """Sum of bin-wise minima of two normalized histograms (1 = identical)."""
    return float(np.minimum(normalize(p), normalize(q)).sum())


def kl_divergence(p, q, eps: float = 1e-4) -> float:
    p, q = normalize(normalize(p) + eps), normalize(normalize(q) + eps)
    return float(np.sum(p * np.log(p / q)))


# =========================================================================== style: past vs present vs base


def _rows(notes):
    return [[round(n.onset_s, 4), round(n.dur_s, 4), n.pitch, n.velocity] for n in notes]


def _notes(rows):
    return [Note(float(a), float(b), int(c), int(d)) for a, b, c, d in rows]


def clips_path(cfg, participant, model) -> Path:
    return cfg.path("results_dir") / participant / "generated" / f"{model.replace(':', '_')}.json"


def load_clips(cfg, participant, model) -> list[dict]:
    """Saved clips (notes/prompt as Note lists, times relative to the continuation start)."""
    p = clips_path(cfg, participant, model)
    clips = json.loads(p.read_text())["clips"] if p.exists() else []
    for c in clips:
        c["notes"], c["prompt"] = _notes(c["notes"]), _notes(c["prompt"])
    return clips


def generate_clips(cfg, participant, models, device=None) -> None:
    """Sample prompts from held-out sessions, continue them with each model, save clips (+ the real continuation as model 'real')."""
    ec = cfg.evaluate
    periods = {"valid": [PAST_VALID], "present": [PRESENT], "both": [PAST_VALID, PRESENT]}[ec.prompt_source]
    usable = [s for s in load_processed_sessions(cfg.path("processed_dir"), participant, periods) if s.notes and s.notes[-1].onset_s > ec.prompt_s + ec.continuation_s]
    rng, prompts = random.Random(ec.seed), []
    for _ in range(ec.n_continuations * 20 if usable else 0):
        if len(prompts) >= ec.n_continuations:
            break
        s = rng.choice(usable)
        t = round(rng.uniform(ec.prompt_s, s.notes[-1].onset_s - ec.continuation_s) * s.bpm / 60) * 60 / s.bpm  # on a beat
        if sum(t - ec.prompt_s <= x.onset_s < t for x in s.notes) >= 4:
            prompts.append((s, t))
    if not prompts:
        raise RuntimeError(f"no usable prompt windows for {participant} in {periods}")
    base = [{"session": s.stem, "period": s.period, "t": t, "bpm": s.bpm, "prompt": [n.shifted(-t) for n in s.notes if t - ec.prompt_s <= n.onset_s < t],
             "notes": [n.shifted(-t) for n in s.notes if t <= n.onset_s < t + ec.continuation_s]} for s, t in prompts]
    out = {"real": base}
    cfg.model.history_s = ec.prompt_s
    for m in models:
        backend = load_backend(m, cfg, participant, device)
        out[m] = [{**c, "notes": [n.shifted(-ec.prompt_s) for n in backend.continue_notes([n.shifted(ec.prompt_s) for n in c["prompt"]], ec.prompt_s,
                                                                                           ec.prompt_s + ec.continuation_s, top_p=cfg.model.top_p, seed=ec.seed + i)]}
                  for i, c in enumerate(base)]
        log.info("%s: %d clips, %.1f notes/clip", m, len(out[m]), np.mean([len(c["notes"]) for c in out[m]]))
    for m, clips in out.items():
        p = clips_path(cfg, participant, m)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"participant": participant, "model": m, "clips": [{**c, "prompt": _rows(c["prompt"]), "notes": _rows(c["notes"])} for c in clips]}))
        for i, c in enumerate(clips):
            write_midi({"prompt": c["prompt"], m: c["notes"]}, p.with_suffix("") / f"clip_{i:03d}.mid", bpm=c["bpm"])


def style(cfg, participant, models) -> pd.DataFrame:
    """Overlap/KL of pooled feature histograms: each model (and real held-out playing) vs real Past, Present and other players."""
    ec, bpb, pdir = cfg.evaluate, cfg.tempo.beats_per_bar, cfg.path("processed_dir")
    sess = load_processed_sessions(pdir, participant)
    hist = lambda ss: pool([feature_hists(s.notes, s.bpm, bpb) for s in ss if s.notes])  # noqa: E731
    refs = {"past": hist([s for s in sess if s.period == PAST_TRAIN]), "present": hist([s for s in sess if s.period == PRESENT]),
            "others": hist([s for p in list_participants(pdir) if p != participant for s in load_processed_sessions(pdir, p)])}
    srcs, clip_rows = {}, []
    for m in ["real", *models]:
        clips = load_clips(cfg, participant, m)
        if not clips:
            log.warning("No clips for %s (run without --skip-generate)", m)
            continue
        hs = [feature_hists(c["notes"], c["bpm"], bpb, 0.0, ec.continuation_s) for c in clips]
        srcs[m] = pool(hs)
        for i, (c, h) in enumerate(zip(clips, hs)):
            r = {"model": m, "clip": i, "session": c["session"], "period": c["period"], "n_notes": len(c["notes"])}
            for f in FEATURES:
                if refs["past"] and refs["present"]:
                    r[f"{f}_past_minus_present"] = overlap_area(h[f], refs["past"][f]) - overlap_area(h[f], refs["present"][f])
            clip_rows.append(r)
    if refs["past"] and refs["present"]:
        srcs["real_past"] = refs["past"]  # the player's own drift
    rows = [{"source": s, "reference": r, "feature": f, "overlap": overlap_area(sh[f], rh[f]), "kl": kl_divergence(sh[f], rh[f])}
            for s, sh in srcs.items() for r, rh in refs.items() if rh and not (s == "real_past" and r != "present") for f in FEATURES]
    out = cfg.path("results_dir") / participant
    out.mkdir(parents=True, exist_ok=True)
    df, cdf = pd.DataFrame(rows), pd.DataFrame(clip_rows)
    df.to_csv(out / "style.csv", index=False)
    cdf.to_csv(out / "style_clips.csv", index=False)
    plt = _plt()
    pooled = {**{f"real {k}": v for k, v in refs.items() if v}, **{k: v for k, v in srcs.items() if k not in ("real", "real_past")}}
    fig, axes = plt.subplots(len(FEATURES), 1, figsize=(8, 10))
    for ax, f in zip(axes, FEATURES):
        w = 0.8 / max(len(pooled), 1)
        for i, (name, h) in enumerate(pooled.items()):
            ax.bar(np.arange(len(BINS[f])) + i * w - 0.4 + w / 2, h[f], w, label=name)
        ax.set_xticks(range(len(BINS[f])), BINS[f], fontsize=7)
        ax.set(title=f, ylabel="share")
    axes[0].legend(fontsize=7, ncol=len(pooled))
    fig.tight_layout()
    fig.savefig(out / "style_features.png", dpi=120)
    plt.close(fig)
    if not df.empty:
        log.info("Overlap area (higher = more similar):\n%s", df.pivot_table(index=["source", "reference"], columns="feature", values="overlap").round(3).to_string())
    if "pitch_class_past_minus_present" in cdf:
        log.info("Per-clip overlap(past) - overlap(present), mean by model:\n%s", cdf.groupby("model")[[f"{f}_past_minus_present" for f in FEATURES]].mean().round(3).to_string())
    return df


# =========================================================================== classifiers


def _models(seed=0) -> dict:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {"logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
            "random_forest": RandomForestClassifier(n_estimators=300, random_state=seed, class_weight="balanced")}


def cross_validate(X, y, groups, folds, seed=0) -> dict:
    """Stratified CV grouped by session (a session never sits in both train and test). -> {model: (mean acc, sd, oof predictions)}."""
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedGroupKFold

    n_min = min(len(set(groups[y == c])) for c in np.unique(y))
    if n_min < 2:
        raise ValueError("each class needs at least two sessions")
    cv, out = StratifiedGroupKFold(n_splits=max(2, min(folds, n_min)), shuffle=True, random_state=seed), {}
    for name, model in _models(seed).items():
        accs, pred = [], np.empty_like(y)
        for tr, te in cv.split(X, y, groups):
            pred[te] = clone(model).fit(X[tr], y[tr]).predict(X[te])
            accs.append(float(np.mean(pred[te] == y[te])))
        out[name] = (float(np.mean(accs)), float(np.std(accs)), pred)
    return out


def classifier(cfg, models, participants=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Player-ID and per-player Past-vs-Present classifiers on real windows, then applied to generated clips."""
    ec, bpb = cfg.evaluate, cfg.tempo.beats_per_bar
    participants = list(participants or list_participants(cfg.path("processed_dir")))
    X, y, period, groups = [], [], [], []
    for p in participants:
        for s in load_processed_sessions(cfg.path("processed_dir"), p):
            for w in windows(s.notes, s.bpm, ec.window_bars, bpb):
                X.append(feature_vector(w, s.bpm, bpb))
                y.append(p)
                period.append("present" if s.period == PRESENT else "past")
                groups.append(f"{p}/{s.stem}")
    X, y, period, groups = map(np.array, (X, y, period, groups))
    clip_X = lambda p, m: np.array([feature_vector(c["notes"], c["bpm"], bpb) for c in load_clips(cfg, p, m) if len(c["notes"]) >= 2])  # noqa: E731
    cv_rows, gen_rows = [], []
    if len(set(y)) >= 2:
        res = cross_validate(X, y, groups, ec.cv_folds, ec.seed)
        cv_rows += [{"task": "player_id", "participant": "all", "classifier": k, "accuracy": a, "sd": sd, "chance": 1 / len(set(y)), "n_windows": len(X)}
                    for k, (a, sd, _) in res.items()]
        from sklearn.metrics import ConfusionMatrixDisplay

        plt = _plt()
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ConfusionMatrixDisplay.from_predictions(y, res["logreg"][2], ax=ax, normalize="true", values_format=".2f", colorbar=False)
        fig.tight_layout()
        fig.savefig(cfg.path("results_dir") / "classifier_confusion.png", dpi=120)
        plt.close(fig)
        fitted = {k: m.fit(X, y) for k, m in _models(ec.seed).items()}
        gen_rows += [{"task": "player_id", "participant": p, "model": m, "classifier": k, "share_correct": float(np.mean(f.predict(F) == p)), "n_clips": len(F)}
                     for p in participants for m in models if len(F := clip_X(p, m)) for k, f in fitted.items()]
    else:
        log.warning("Player ID needs at least two participants; skipping")
    for p in participants:
        mask = y == p
        if len(set(period[mask])) < 2:
            continue
        try:
            res = cross_validate(X[mask], period[mask], groups[mask], ec.cv_folds, ec.seed)
        except ValueError as e:
            log.warning("%s Past-vs-Present: %s", p, e)
            continue
        cv_rows += [{"task": "past_vs_present", "participant": p, "classifier": k, "accuracy": a, "sd": sd,
                     "chance": float(max(np.mean(period[mask] == "past"), np.mean(period[mask] == "present"))), "n_windows": int(mask.sum())} for k, (a, sd, _) in res.items()]
        fitted = {k: m.fit(X[mask], period[mask]) for k, m in _models(ec.seed).items()}
        gen_rows += [{"task": "past_vs_present", "participant": p, "model": m, "classifier": k, "share_past": float(np.mean(f.predict(F) == "past")), "n_clips": len(F)}
                     for m in models if len(F := clip_X(p, m)) for k, f in fitted.items()]
    out = cfg.path("results_dir")
    out.mkdir(parents=True, exist_ok=True)
    cv_df, gen_df = pd.DataFrame(cv_rows), pd.DataFrame(gen_rows)
    cv_df.to_csv(out / "classifier.csv", index=False)
    gen_df.to_csv(out / "classifier_generated.csv", index=False)
    log.info("Cross-validated accuracy on real data:\n%s\nGenerated clips:\n%s", cv_df.round(3).to_string(index=False), gen_df.round(3).to_string(index=False))
    return cv_df, gen_df


# =========================================================================== memorization


def interval_tokens(notes, bpm: float, with_rhythm: bool = False) -> list:
    line = top_line(notes)
    return [(b.pitch - a.pitch, round((b.onset_s - a.onset_s) * bpm / 15)) if with_rhythm else b.pitch - a.pitch for a, b in zip(line, line[1:])]


class NgramIndex:
    """n-gram sets over a corpus of token sequences."""

    def __init__(self, corpus) -> None:
        self.corpus, self._sets = [list(s) for s in corpus], {}

    def grams(self, n: int) -> set:
        if n not in self._sets:
            self._sets[n] = {tuple(s[i:i + n]) for s in self.corpus for i in range(len(s) - n + 1)}
        return self._sets[n]

    def longest_common(self, q) -> int:
        """Longest contiguous run of q found in the corpus (binary search: a common run of n implies one of n-1)."""
        lo, hi = 0, len(q)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            g = self.grams(mid)
            lo, hi = (mid, hi) if any(tuple(q[i:i + mid]) in g for i in range(len(q) - mid + 1)) else (lo, mid - 1)
        return lo

    def share_found(self, q, n: int) -> float:
        qs = [tuple(q[i:i + n]) for i in range(len(q) - n + 1)]
        return float(np.mean([x in self.grams(n) for x in qs])) if qs else float("nan")


def memorization(cfg, participant, models) -> pd.DataFrame:
    """Longest copied interval run and share of n-grams found in the Past training sessions, per generated clip."""
    train = load_processed_sessions(cfg.path("processed_dir"), participant, [PAST_TRAIN])
    if not train:
        raise FileNotFoundError(f"no Past training sessions for {participant}")
    n = cfg.evaluate.ngram_n
    idx = {kind: NgramIndex([interval_tokens(s.notes, s.bpm, kind == "interval_ioi") for s in train]) for kind in ("interval", "interval_ioi")}
    rows = [{"model": m, "clip": i, "tokens": kind, "length": len(q), "longest_copy": ix.longest_common(q), f"share_{n}grams_in_train": ix.share_found(q, n)}
            for m in models for i, c in enumerate(load_clips(cfg, participant, m)) for kind, ix in idx.items()
            for q in [interval_tokens(c["notes"], c["bpm"], kind == "interval_ioi")]]
    df = pd.DataFrame(rows)
    out = cfg.path("results_dir") / participant
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "memorization.csv", index=False)
    if not df.empty:
        s = df.groupby(["model", "tokens"]).agg(clips=("clip", "count"), longest_copy_mean=("longest_copy", "mean"), longest_copy_max=("longest_copy", "max"),
                                                share_mean=(f"share_{n}grams_in_train", "mean")).round(3)
        s.to_csv(out / "memorization_summary.csv")
        log.info("Memorization vs Past training data (%d-grams):\n%s", n, s.to_string())
    return df


# =========================================================================== latency


def read_logs(paths) -> list[dict]:
    """Generation records from jam logs, annotated with mode/condition/participant."""
    out = []
    for p in paths:
        meta = {}
        for line in Path(p).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r["type"] == "session_start":
                    meta = {k: r.get(k) for k in ("mode", "condition", "participant")}
                elif r["type"] == "generation":
                    out.append({**meta, "file": Path(p).name, **r})
    return out


def latency(records, by=("mode",)) -> pd.DataFrame:
    """Per group: latency distribution of generation and first note, missed deadlines, late notes, headroom before the answer starts."""
    q = lambda x, p: float(np.percentile(x, p)) if len(x) else float("nan")  # noqa: E731
    rows = []
    for key, g in pd.DataFrame(records).groupby(list(by), dropna=False):
        lat, first = g["latency_s"].dropna().to_numpy(float), g["first_note_latency_s"].dropna().to_numpy(float)
        head = (g["start_s"] - g["requested_at"] - g["first_note_latency_s"]).dropna().to_numpy(float)
        rows.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))), "generations": len(g), "latency_mean_s": lat.mean() if len(lat) else np.nan,
                     **{f"latency_p{p}_s": q(lat, p) for p in (50, 90, 95, 99)}, "latency_max_s": lat.max() if len(lat) else np.nan,
                     "first_note_median_s": q(first, 50), "first_note_p95_s": q(first, 95), "first_note_headroom_median_s": q(head, 50),
                     "missed_deadlines": int(g["missed"].fillna(False).astype(bool).sum()), "missed_rate": g["missed"].fillna(False).astype(bool).mean(),
                     "late_notes": int(g.get("n_late", pd.Series(dtype=float)).fillna(0).sum()), "notes_per_generation": g["n_notes"].fillna(0).mean()})
    return pd.DataFrame(rows)


# =========================================================================== user study


LIKERT = ["enjoyment", "felt_like_me", "amusement", "discomfort"]
CSI = ["collab", "enjoy", "explore", "express", "immerse", "effort"]


def study(csv_path, out_dir: Path) -> dict:
    """Questionnaire CSV (format: questionnaire.md) -> descriptives, CSI, recognition (binomial test), exploratory paired tests, plots."""
    from scipy.stats import binomtest, friedmanchisquare, wilcoxon

    df = pd.read_csv(csv_path)
    if missing := {"participant", "partner_code", "condition"} - set(df.columns):
        raise ValueError(f"questionnaire CSV is missing columns: {sorted(missing)}")
    if all(f"csi_{f}_{i}" in df for f in CSI for i in (1, 2)):  # CSI = sum(factor score * weight) / 3, default weight 2.5
        for f in CSI:
            df[f"csi_{f}"] = df[f"csi_{f}_1"] + df[f"csi_{f}_2"]
        df["csi"] = sum(df[f"csi_{f}"] * (df[f"csi_w_{f}"] if f"csi_w_{f}" in df else 2.5) for f in CSI) / 3.0
    items = [c for c in LIKERT if c in df] + (["csi"] + [f"csi_{f}" for f in CSI] if "csi" in df else [])
    by = ["condition", "mode"] if "mode" in df and df["mode"].nunique() > 1 else ["condition"]
    out_dir.mkdir(parents=True, exist_ok=True)
    desc = pd.DataFrame([{**dict(zip(by, k if isinstance(k, tuple) else (k,))), "item": it, "n": len(x := g[it].dropna().astype(float)), "mean": x.mean(),
                          "sd": x.std(ddof=1) if len(x) > 1 else np.nan, "median": x.median(), "q1": x.quantile(0.25), "q3": x.quantile(0.75)}
                         for k, g in df.groupby(by) for it in items])
    desc.to_csv(out_dir / "descriptives.csv", index=False)

    rec_rows = []  # recognition: did they pick their own (personal) partner? chance = 1 / partners played
    for p, g in df.groupby("participant"):
        personal = g.loc[g["condition"] == "personal", "partner_code"]
        if personal.empty or "guessed_self" not in g or not g["guessed_self"].notna().any():
            continue
        k = g["partner_code"].nunique()
        rec_rows.append({"participant": p, "personal_code": str(personal.iloc[0]), "guessed_self": str(g["guessed_self"].dropna().iloc[0]).strip(), "n_partners": k,
                         "chance": 1.0 / k, "correct": str(g["guessed_self"].dropna().iloc[0]).strip().upper() == str(personal.iloc[0]).upper()})
    rec = pd.DataFrame(rec_rows)
    rec.to_csv(out_dir / "recognition.csv", index=False)
    rec_sum = {}
    if not rec.empty:
        hits, n, chance = int(rec["correct"].sum()), len(rec), float(rec["chance"].mean())
        rec_sum = {"n": n, "correct": hits, "accuracy": hits / n, "chance": chance, "p_binomial_greater": float(binomtest(hits, n, chance, alternative="greater").pvalue)}
        log.info("Recognition: %d/%d correct (chance %.0f%%, one-sided binomial p = %.3f)", hits, n, 100 * chance, rec_sum["p_binomial_greater"])

    tests, conds = [], sorted(df["condition"].unique())  # exploratory only: with 4-6 participants report descriptives
    for it in items:
        w = df.pivot_table(index="participant", columns="condition", values=it, aggfunc="mean")
        for other in [c for c in conds if c != "personal" and "personal" in w and c in w]:
            pair = w[["personal", other]].dropna()
            d = pair["personal"] - pair[other]
            r = {"item": it, "test": f"wilcoxon personal vs {other}", "n": len(pair), "mean_diff": d.mean(), "median_diff": d.median(), "statistic": np.nan, "p": np.nan}
            if len(pair) >= 3 and (d != 0).any():
                res = wilcoxon(pair["personal"], pair[other], zero_method="zsplit")
                r.update(statistic=float(res.statistic), p=float(res.pvalue))
            tests.append(r)
        if len(conds) >= 3 and len(c := w.dropna()) >= 3:
            res = friedmanchisquare(*[c[k] for k in c.columns])
            tests.append({"item": it, "test": "friedman", "n": len(c), "statistic": float(res.statistic), "p": float(res.pvalue)})
    tests = pd.DataFrame(tests)
    tests.to_csv(out_dir / "tests.csv", index=False)

    plt, order = _plt(), sorted(conds, key=lambda c: (c != "personal", c))
    for name, its in (("items", [c for c in LIKERT if c in df]), ("csi", ["csi"] if "csi" in df else [])):
        if not its:
            continue
        fig, axes = plt.subplots(1, len(its), figsize=(3 * len(its), 3.2), squeeze=False)
        for ax, it in zip(axes[0], its):
            data = [df.loc[df["condition"] == c, it].dropna().astype(float).values for c in order]
            ax.boxplot(data, widths=0.5, showfliers=False)
            for i, d in enumerate(data):
                ax.scatter(np.full(len(d), i + 1) + np.random.default_rng(i).uniform(-0.12, 0.12, len(d)), d, s=14, alpha=0.7, zorder=3)
            ax.set_xticks(range(1, len(order) + 1), order, rotation=20)
            ax.set_title(it)
        fig.tight_layout()
        fig.savefig(out_dir / f"{name}.png", dpi=120)
        plt.close(fig)
    log.info("Descriptives:\n%s", desc.round(2).to_string(index=False))
    return {"descriptives": desc, "recognition": rec, "recognition_summary": rec_sum, "tests": tests}


# =========================================================================== CLI


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=None)
    common.add_argument("-v", "--verbose", action="store_true")
    p = sub.add_parser("style", parents=[common], help="Past vs Present vs Base style similarity")
    p.add_argument("--participant", required=True)
    p.add_argument("--models", default="personal,base")
    p.add_argument("--n", type=int, help="number of continuations")
    p.add_argument("--skip-generate", action="store_true")
    p.add_argument("--device", choices=["auto", "mps", "cpu"])
    p = sub.add_parser("classifier", parents=[common], help="player-ID and Past-vs-Present classifiers")
    p.add_argument("--models", default="real,personal,base")
    p.add_argument("--participant", action="append")
    p = sub.add_parser("memorization", parents=[common], help="copying of training data")
    p.add_argument("--participant", required=True)
    p.add_argument("--models", default="real,personal,base")
    p = sub.add_parser("latency", parents=[common], help="latency from jam logs")
    p.add_argument("logs", nargs="+")
    p.add_argument("--by", default="mode")
    p = sub.add_parser("study", parents=[common], help="questionnaire analysis")
    p.add_argument("csv")
    a = ap.parse_args(argv)
    setup_logging(a.verbose)
    cfg = load_config(a.config)
    models = [m.strip() for m in getattr(a, "models", "").split(",") if m.strip()]
    if a.cmd == "style":
        if a.n:
            cfg.evaluate.n_continuations = a.n
        if not a.skip_generate:
            generate_clips(cfg, a.participant, models, a.device)
        style(cfg, a.participant, models)
    elif a.cmd == "classifier":
        classifier(cfg, models, a.participant)
    elif a.cmd == "memorization":
        memorization(cfg, a.participant, models)
    elif a.cmd == "latency":
        df = latency(read_logs(a.logs), [k.strip() for k in a.by.split(",")])
        out = cfg.path("results_dir") / "latency.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        log.info("Latency summary:\n%s\nWrote %s", df.round(3).T.to_string(), out)
    else:
        study(a.csv, cfg.path("results_dir") / "study")


if __name__ == "__main__":
    main()
