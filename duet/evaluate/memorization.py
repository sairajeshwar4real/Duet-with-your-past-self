"""How much does a model copy its training data?

Example::

    python -m duet.evaluate.memorization --participant P01

For each generated clip (``results/P01/generated/<model>.json``) we take the top-line
interval sequence and compute, against the participant's Past *training* sessions:

* ``longest_copy``: the longest run of consecutive intervals that also occurs in training
  (transposition-invariant), via binary search over hashed n-gram sets;
* ``share_ngrams_in_train``: the share of the clip's ``ngram_n``-grams (default 8
  intervals) found anywhere in training.

Both are computed for pitch only (``interval``) and pitch + rhythm (``interval_ioi``:
(interval, IOI in 16ths) pairs). The ``real`` clips (held-out human continuations) are
the reference: how much the player repeats themselves.
Outputs ``results/P01/memorization.csv`` (per clip) and ``memorization_summary.csv``.
"""
from __future__ import annotations

import argparse
import logging
from typing import Hashable, Optional, Sequence

import numpy as np

from duet.config import Config, load_config, setup_logging
from duet.licks import top_line
from duet.preprocess import PAST_TRAIN, load_processed_sessions
from duet.tokens import Note

log = logging.getLogger(__name__)


def interval_tokens(notes: Sequence[Note], bpm: float, with_rhythm: bool = False) -> list[Hashable]:
    line = top_line(notes)
    sixteenth = 60.0 / bpm / 4
    out: list[Hashable] = []
    for a, b in zip(line[:-1], line[1:]):
        iv = b.pitch - a.pitch
        out.append((iv, int(round((b.onset_s - a.onset_s) / sixteenth))) if with_rhythm else iv)
    return out


class NgramIndex:
    """Lazily built n-gram sets over a corpus of token sequences."""

    def __init__(self, corpus: Sequence[Sequence[Hashable]]) -> None:
        self.corpus = [list(s) for s in corpus]
        self._sets: dict[int, set] = {}

    def grams(self, n: int) -> set:
        if n not in self._sets:
            self._sets[n] = {tuple(s[i : i + n]) for s in self.corpus for i in range(len(s) - n + 1)}
        return self._sets[n]

    def contains_any(self, query: Sequence[Hashable], n: int) -> bool:
        g = self.grams(n)
        return any(tuple(query[i : i + n]) in g for i in range(len(query) - n + 1))

    def longest_common(self, query: Sequence[Hashable]) -> int:
        """Length of the longest contiguous subsequence of ``query`` found in the corpus."""
        lo, hi = 0, len(query)
        while lo < hi:  # monotone: a common run of length n implies one of length n-1
            mid = (lo + hi + 1) // 2
            if self.contains_any(query, mid):
                lo = mid
            else:
                hi = mid - 1
        return lo

    def share_found(self, query: Sequence[Hashable], n: int) -> float:
        qs = [tuple(query[i : i + n]) for i in range(len(query) - n + 1)]
        if not qs:
            return float("nan")
        g = self.grams(n)
        return float(np.mean([q in g for q in qs]))


def run(cfg: Config, participant: str, models: Sequence[str]) -> list[dict]:
    import pandas as pd

    from duet.evaluate.style import load_clips

    train = load_processed_sessions(cfg.path("processed_dir"), participant, [PAST_TRAIN])
    if not train:
        raise FileNotFoundError(f"no Past training sessions for {participant}")
    n = cfg.evaluate.ngram_n
    indexes = {
        "interval": NgramIndex([interval_tokens(s.notes, s.bpm) for s in train]),
        "interval_ioi": NgramIndex([interval_tokens(s.notes, s.bpm, True) for s in train]),
    }
    rows = []
    for model in models:
        clips = load_clips(cfg, participant, model)
        if not clips:
            log.warning("no clips for %s/%s", participant, model)
            continue
        for i, c in enumerate(clips):
            for kind, idx in indexes.items():
                q = interval_tokens(c["notes"], c["bpm"], kind == "interval_ioi")
                rows.append({"model": model, "clip": i, "tokens": kind, "length": len(q),
                             "longest_copy": idx.longest_common(q), f"share_{n}grams_in_train": idx.share_found(q, n)})
    df = pd.DataFrame(rows)
    out_dir = cfg.path("results_dir") / participant
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "memorization.csv", index=False)
    if not df.empty:
        summary = df.groupby(["model", "tokens"]).agg(
            clips=("clip", "count"), longest_copy_mean=("longest_copy", "mean"), longest_copy_max=("longest_copy", "max"),
            share_mean=(f"share_{n}grams_in_train", "mean"),
        ).round(3)
        summary.to_csv(out_dir / "memorization_summary.csv")
        log.info("Memorization vs Past training data (%d-grams):\n%s", n, summary.to_string())
    return rows


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Longest copied interval n-gram and n-gram overlap with training data.")
    parser.add_argument("--participant", required=True)
    parser.add_argument("--models", default="real,personal,base")
    parser.add_argument("--n", type=int, default=None, help="n-gram length (default: config evaluate.ngram_n)")
    parser.add_argument("--config", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    cfg = load_config(args.config)
    if args.n:
        cfg.evaluate.ngram_n = args.n
    run(cfg, args.participant, [m.strip() for m in args.models.split(",") if m.strip()])


if __name__ == "__main__":
    main()
