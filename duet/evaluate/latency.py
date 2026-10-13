"""Latency statistics from jam logs.

Example::

    python -m duet.evaluate.latency logs/*.jsonl

Per mode (and condition): number of generations, latency distribution (mean, median,
p90, p95, p99, max) of the full generation and of the first note, missed-deadline rate
(simultaneous mode), late notes dropped (call-and-response), and how far before its
start each call-and-response answer was ready. Writes ``results/latency.csv`` and
``results/latency.png``.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from duet.config import load_config, setup_logging

log = logging.getLogger(__name__)


def read_logs(paths: Sequence[str | Path]) -> list[dict]:
    """Generation records annotated with mode, condition and file."""
    out = []
    for p in paths:
        meta: dict = {}
        with open(p) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["type"] == "session_start":
                    meta = {"mode": r.get("mode"), "condition": r.get("condition"), "participant": r.get("participant")}
                elif r["type"] == "generation":
                    out.append({**meta, "file": Path(p).name, **r, "mode": r.get("mode", meta.get("mode"))})
    return out


def _q(x: np.ndarray, q: float) -> float:
    return float(np.percentile(x, q)) if len(x) else float("nan")


def summarize(records: Sequence[dict], by: Sequence[str] = ("mode",)) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for r in records:
        groups.setdefault(tuple(r.get(k) for k in by), []).append(r)
    rows = []
    for key, rs in sorted(groups.items(), key=lambda kv: tuple(str(k) for k in kv[0])):
        lat = np.array([r["latency_s"] for r in rs if r.get("latency_s") is not None], dtype=float)
        first = np.array([r["first_note_latency_s"] for r in rs if r.get("first_note_latency_s") is not None], dtype=float)
        missed = sum(bool(r.get("missed")) for r in rs)
        headroom = np.array([r["start_s"] - r["requested_at"] - r["first_note_latency_s"] for r in rs
                             if r.get("first_note_latency_s") is not None and r.get("start_s") is not None], dtype=float)
        rows.append({
            **dict(zip(by, key)),
            "generations": len(rs),
            "latency_mean_s": float(lat.mean()) if len(lat) else float("nan"),
            "latency_median_s": _q(lat, 50), "latency_p90_s": _q(lat, 90), "latency_p95_s": _q(lat, 95), "latency_p99_s": _q(lat, 99),
            "latency_max_s": float(lat.max()) if len(lat) else float("nan"),
            "first_note_median_s": _q(first, 50), "first_note_p95_s": _q(first, 95),
            "first_note_headroom_median_s": _q(headroom, 50),
            "missed_deadlines": missed, "missed_rate": missed / len(rs) if rs else float("nan"),
            "late_notes": int(sum(r.get("n_late", 0) or 0 for r in rs)),
            "notes_per_generation": float(np.mean([r.get("n_notes", 0) or 0 for r in rs])),
        })
    return rows


def plot(records: Sequence[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    modes = sorted({r["mode"] for r in records})
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for m in modes:
        lat = [r["latency_s"] * 1000 for r in records if r["mode"] == m and r.get("latency_s") is not None]
        ax.hist(lat, bins=30, alpha=0.6, label=f"{m} (n={len(lat)})")
    ax.set_xlabel("generation latency (ms)")
    ax.set_ylabel("count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv: Optional[list[str]] = None) -> None:
    import pandas as pd

    parser = argparse.ArgumentParser(description="Generation latency and missed deadlines from jam logs.")
    parser.add_argument("logs", nargs="+", help="JSONL jam logs")
    parser.add_argument("--by", default="mode", help="comma-separated grouping keys, e.g. mode,condition")
    parser.add_argument("--out", default=None, help="output CSV (default: results/latency.csv)")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    records = read_logs(args.logs)
    if not records:
        parser.error("no generation records found")
    rows = summarize(records, [k.strip() for k in args.by.split(",")])
    out = Path(args.out) if args.out else cfg.path("results_dir") / "latency.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    plot(records, out.with_suffix(".png"))
    log.info("Latency summary (%d generations):\n%s", len(records), df.round(3).T.to_string())
    log.info("Wrote %s", out)


if __name__ == "__main__":
    main()
