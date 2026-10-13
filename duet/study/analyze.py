"""Analyse the user-study questionnaire (see ``questionnaire.md`` for the CSV format).

Example::

    python -m duet.study.analyze results/questionnaire.csv

Outputs in ``results/study/``:

* ``descriptives.csv``: n, mean, sd, median, IQR per condition (and mode) for every item + CSI
* ``recognition.csv``: per participant, which code was the personal model and whether they
  guessed it; overall accuracy with an exact binomial test against chance (1 / #partners)
* ``tests.csv``: exploratory paired Wilcoxon tests personal vs each other condition, and a
  Friedman test across conditions when every participant did all of them. With 4 to 6
  participants these are descriptive only; report effect sizes and individual data.
* ``items.png``, ``csi.png``: per-condition boxplots with individual points
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from duet.config import load_config, setup_logging

log = logging.getLogger(__name__)

LIKERT_ITEMS = ["enjoyment", "felt_like_me", "amusement", "discomfort"]
CSI_FACTORS = ["collab", "enjoy", "explore", "express", "immerse", "effort"]


def add_csi(df: pd.DataFrame) -> pd.DataFrame:
    """Factor scores (sum of two 0-10 items) and the CSI (0-100).

    CSI = sum(factor_score * weight) / 3, where the weights are the paired-comparison
    counts (summing to 15). Without ``csi_w_*`` columns all weights are 2.5.
    """
    df = df.copy()
    have_items = all(f"csi_{f}_{i}" in df for f in CSI_FACTORS for i in (1, 2))
    if not have_items:
        return df
    for f in CSI_FACTORS:
        df[f"csi_{f}"] = df[f"csi_{f}_1"] + df[f"csi_{f}_2"]
    weights = {f: (df[f"csi_w_{f}"] if f"csi_w_{f}" in df else 2.5) for f in CSI_FACTORS}
    df["csi"] = sum(df[f"csi_{f}"] * weights[f] for f in CSI_FACTORS) / 3.0
    return df


def descriptives(df: pd.DataFrame, items: list[str], by: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        for item in items:
            x = g[item].dropna().astype(float)
            rows.append({**dict(zip(by, key)), "item": item, "n": len(x), "mean": x.mean(), "sd": x.std(ddof=1) if len(x) > 1 else np.nan,
                         "median": x.median(), "q1": x.quantile(0.25), "q3": x.quantile(0.75)})
    return pd.DataFrame(rows)


def recognition(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Was the personal model recognised? Chance = 1 / number of partners played."""
    from scipy.stats import binomtest

    rows = []
    for p, g in df.groupby("participant"):
        personal = g.loc[g["condition"] == "personal", "partner_code"]
        if personal.empty or "guessed_self" not in g:
            continue
        guess = str(g["guessed_self"].dropna().iloc[0]).strip() if g["guessed_self"].notna().any() else ""
        k = g["partner_code"].nunique()
        rows.append({"participant": p, "personal_code": str(personal.iloc[0]), "guessed_self": guess, "n_partners": k,
                     "correct": guess.upper() == str(personal.iloc[0]).upper(), "chance": 1.0 / k,
                     "confidence": g["guess_confidence"].dropna().iloc[0] if "guess_confidence" in g and g["guess_confidence"].notna().any() else np.nan})
    rec = pd.DataFrame(rows)
    if rec.empty:
        return rec, {}
    n, hits = len(rec), int(rec["correct"].sum())
    chance = float(rec["chance"].mean())
    test = binomtest(hits, n, chance, alternative="greater")
    return rec, {"n": n, "correct": hits, "accuracy": hits / n, "chance": chance, "p_binomial_greater": float(test.pvalue)}


def paired_tests(df: pd.DataFrame, items: list[str]) -> pd.DataFrame:
    from scipy.stats import friedmanchisquare, wilcoxon

    rows = []
    conds = sorted(df["condition"].unique())
    wide = {item: df.pivot_table(index="participant", columns="condition", values=item, aggfunc="mean") for item in items}
    for item, w in wide.items():
        for other in [c for c in conds if c != "personal"]:
            if "personal" not in w or other not in w:
                continue
            pair = w[["personal", other]].dropna()
            d = pair["personal"] - pair[other]
            row = {"item": item, "test": f"wilcoxon personal vs {other}", "n": len(pair), "mean_diff": d.mean(),
                   "median_diff": d.median(), "statistic": np.nan, "p": np.nan}
            if len(pair) >= 3 and (d != 0).any():
                res = wilcoxon(pair["personal"], pair[other], zero_method="zsplit")
                row.update(statistic=float(res.statistic), p=float(res.pvalue))
            rows.append(row)
        complete = w.dropna()
        if len(conds) >= 3 and len(complete) >= 3:
            res = friedmanchisquare(*[complete[c] for c in complete.columns])
            rows.append({"item": item, "test": "friedman", "n": len(complete), "mean_diff": np.nan, "median_diff": np.nan,
                         "statistic": float(res.statistic), "p": float(res.pvalue)})
    return pd.DataFrame(rows)


def plot_items(df: pd.DataFrame, items: list[str], path: Path, title: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conds = sorted(df["condition"].unique(), key=lambda c: (c != "personal", c))
    fig, axes = plt.subplots(1, len(items), figsize=(3 * len(items), 3.2), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, item in zip(axes[0], items):
        data = [df.loc[df["condition"] == c, item].dropna().astype(float).values for c in conds]
        ax.boxplot(data, widths=0.5, showfliers=False)
        for i, d in enumerate(data):
            ax.scatter(np.full(len(d), i + 1) + rng.uniform(-0.12, 0.12, len(d)), d, s=14, alpha=0.7, zorder=3)
        ax.set_xticks(range(1, len(conds) + 1))
        ax.set_xticklabels(conds, rotation=20)
        ax.set_title(item)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def analyze(csv_path: str | Path, out_dir: Path) -> dict:
    df = add_csi(pd.read_csv(csv_path))
    required = {"participant", "partner_code", "condition"}
    if missing := required - set(df.columns):
        raise ValueError(f"questionnaire CSV is missing columns: {sorted(missing)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    items = [c for c in LIKERT_ITEMS if c in df] + (["csi"] + [f"csi_{f}" for f in CSI_FACTORS] if "csi" in df else [])
    by = ["condition", "mode"] if "mode" in df and df["mode"].nunique() > 1 else ["condition"]
    desc = descriptives(df, items, by)
    desc.to_csv(out_dir / "descriptives.csv", index=False)
    rec, rec_summary = recognition(df)
    rec.to_csv(out_dir / "recognition.csv", index=False)
    tests = paired_tests(df, items)
    tests.to_csv(out_dir / "tests.csv", index=False)
    plot_items(df, [c for c in LIKERT_ITEMS if c in df], out_dir / "items.png", "Per-jam ratings (1-7)")
    if "csi" in df:
        plot_items(df, ["csi"], out_dir / "csi.png", "Creativity Support Index (0-100)")

    log.info("Descriptives:\n%s", desc.round(2).to_string(index=False))
    if rec_summary:
        log.info("Recognition: %d/%d correct (%.0f%%, chance %.0f%%, one-sided binomial p = %.3f)", rec_summary["correct"], rec_summary["n"],
                 100 * rec_summary["accuracy"], 100 * rec_summary["chance"], rec_summary["p_binomial_greater"])
    if not tests.empty:
        log.info("Exploratory tests (small n, interpret descriptively):\n%s", tests.round(3).to_string(index=False))
    log.info("Wrote results to %s", out_dir)
    return {"descriptives": desc, "recognition": rec, "recognition_summary": rec_summary, "tests": tests}


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Questionnaire CSV -> descriptives, recognition accuracy, plots.")
    parser.add_argument("csv", help="questionnaire CSV (see duet/study/questionnaire.md)")
    parser.add_argument("--out", default=None, help="output dir (default: results/study)")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    analyze(args.csv, Path(args.out) if args.out else cfg.path("results_dir") / "study")


if __name__ == "__main__":
    main()
