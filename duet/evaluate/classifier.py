"""Player-ID (and Past-vs-Present) classifiers on real data, applied to generated clips.

Example::

    python -m duet.evaluate.classifier
    python -m duet.evaluate.classifier --models personal,base

1. Real data -> windows of ``window_bars`` bars -> :func:`feature_vector`.
2. Player ID: logistic regression and random forest, cross-validated with sessions as
   groups (StratifiedGroupKFold), so windows of one session never sit in both train and
   test folds.
3. Fit on all real data, then label each generated clip
   (``results/<P>/generated/<model>.json``); report the share labelled as the correct
   player, per model.
4. Per participant with both periods: a Past-vs-Present classifier (same features and CV),
   then the share of generated clips labelled "past". This tests directly whether the
   personal model sounds like the past self.

Outputs ``results/classifier.csv``, ``results/classifier_generated.csv`` and
``results/classifier_confusion.png``.
"""
from __future__ import annotations

import argparse
import logging
from typing import Optional, Sequence

import numpy as np

from duet.config import Config, load_config, setup_logging
from duet.evaluate.features import feature_vector, windows
from duet.preprocess import PRESENT, list_participants, load_processed_sessions

log = logging.getLogger(__name__)


def make_models(seed: int = 0) -> dict:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0)),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=seed, class_weight="balanced"),
    }


def build_dataset(cfg: Config, participants: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return X, player labels, period labels ("past"/"present") and session groups."""
    X, y, period, groups = [], [], [], []
    bpb = cfg.tempo.beats_per_bar
    for p in participants:
        for s in load_processed_sessions(cfg.path("processed_dir"), p):
            for _, w in windows(s.notes, s.bpm, cfg.evaluate.window_bars, bpb):
                X.append(feature_vector(w, s.bpm, bpb))
                y.append(p)
                period.append("present" if s.period == PRESENT else "past")
                groups.append(f"{p}/{s.stem}")
    return np.array(X), np.array(y), np.array(period), np.array(groups)


def cross_validate(X: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int, seed: int = 0) -> dict[str, tuple[float, float, np.ndarray]]:
    """Grouped stratified CV; returns {model: (mean acc, sd, out-of-fold predictions)}."""
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedGroupKFold

    n_groups_min = min(len(set(groups[y == c])) for c in np.unique(y))
    k = max(2, min(folds, n_groups_min))
    if n_groups_min < 2:
        raise ValueError("each class needs at least two sessions for grouped cross-validation")
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    out = {}
    for name, model in make_models(seed).items():
        accs, pred = [], np.empty_like(y)
        for tr, te in cv.split(X, y, groups):
            m = clone(model).fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
            accs.append(float(np.mean(pred[te] == y[te])))
        out[name] = (float(np.mean(accs)), float(np.std(accs)), pred)
    return out


def clip_features(cfg: Config, participant: str, model: str) -> np.ndarray:
    from duet.evaluate.style import load_clips

    clips = load_clips(cfg, participant, model)
    return np.array([feature_vector(c["notes"], c["bpm"], cfg.tempo.beats_per_bar) for c in clips if len(c["notes"]) >= 2])


def plot_confusion(y: np.ndarray, pred: np.ndarray, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(y, pred, ax=ax, normalize="true", values_format=".2f", colorbar=False)
    ax.set_title("player ID (out-of-fold)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run(cfg: Config, models: Sequence[str], participants: Optional[Sequence[str]] = None) -> tuple[list[dict], list[dict]]:
    import pandas as pd

    participants = list(participants or list_participants(cfg.path("processed_dir")))
    X, y, period, groups = build_dataset(cfg, participants)
    log.info("%d windows of %d bars from %d participants", len(X), cfg.evaluate.window_bars, len(participants))
    cv_rows: list[dict] = []
    gen_rows: list[dict] = []
    seed = cfg.evaluate.seed
    out_dir = cfg.path("results_dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- player ID
    if len(set(y)) >= 2:
        res = cross_validate(X, y, groups, cfg.evaluate.cv_folds, seed)
        for name, (acc, sd, pred) in res.items():
            cv_rows.append({"task": "player_id", "participant": "all", "classifier": name, "accuracy": acc, "sd": sd,
                            "chance": 1 / len(set(y)), "n_windows": len(X)})
        plot_confusion(y, res["logreg"][2], out_dir / "classifier_confusion.png")
        fitted = {name: m.fit(X, y) for name, m in make_models(seed).items()}
        for p in participants:
            for model in models:
                F = clip_features(cfg, p, model)
                if len(F) == 0:
                    continue
                for name, m in fitted.items():
                    gen_rows.append({"task": "player_id", "participant": p, "model": model, "classifier": name,
                                     "share_correct": float(np.mean(m.predict(F) == p)), "n_clips": len(F)})
    else:
        log.warning("Player ID needs at least two participants; skipping")

    # ---- Past vs Present, per participant
    for p in participants:
        mask = y == p
        if len(set(period[mask])) < 2:
            continue
        try:
            res = cross_validate(X[mask], period[mask], groups[mask], cfg.evaluate.cv_folds, seed)
        except ValueError as e:
            log.warning("%s Past-vs-Present: %s", p, e)
            continue
        for name, (acc, sd, _) in res.items():
            cv_rows.append({"task": "past_vs_present", "participant": p, "classifier": name, "accuracy": acc, "sd": sd,
                            "chance": float(max(np.mean(period[mask] == "past"), np.mean(period[mask] == "present"))), "n_windows": int(mask.sum())})
        fitted = {name: m.fit(X[mask], period[mask]) for name, m in make_models(seed).items()}
        for model in models:
            F = clip_features(cfg, p, model)
            if len(F) == 0:
                continue
            for name, m in fitted.items():
                gen_rows.append({"task": "past_vs_present", "participant": p, "model": model, "classifier": name,
                                 "share_past": float(np.mean(m.predict(F) == "past")), "n_clips": len(F)})

    pd.DataFrame(cv_rows).to_csv(out_dir / "classifier.csv", index=False)
    pd.DataFrame(gen_rows).to_csv(out_dir / "classifier_generated.csv", index=False)
    if cv_rows:
        log.info("Cross-validated accuracy on real data:\n%s", pd.DataFrame(cv_rows).round(3).to_string(index=False))
    if gen_rows:
        log.info("Generated clips:\n%s", pd.DataFrame(gen_rows).round(3).to_string(index=False))
    return cv_rows, gen_rows


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Player-ID and Past-vs-Present classifiers; apply to generated clips.")
    parser.add_argument("--models", default="real,personal,base", help="generated-clip sets to label (see duet.evaluate.style)")
    parser.add_argument("--participant", action="append", help="restrict to these participants (default: all)")
    parser.add_argument("--config", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    cfg = load_config(args.config)
    run(cfg, [m.strip() for m in args.models.split(",") if m.strip()], args.participant)


if __name__ == "__main__":
    main()
