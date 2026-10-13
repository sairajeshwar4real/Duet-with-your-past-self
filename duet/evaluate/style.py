"""Does the personal model sound like the player's *past* self more than their present self?

Example::

    python -m duet.evaluate.style --participant P01                 # generate + analyse
    python -m duet.evaluate.style --participant P01 --skip-generate # re-analyse saved clips

1. Sample ``n_continuations`` prompts of ``prompt_s`` seconds from held-out sessions
   (``prompt_source``: Past-valid, Present, or both) and generate ``continuation_s``
   seconds with each model (default: personal and base). The real continuation of each
   prompt is kept as model ``real``. Clips go to ``results/P01/generated/<model>.json``
   (+ MIDI files for listening).
2. Pool feature histograms (pitch-class, interval, IOI, density) per source and compare
   with real Past (training sessions), real Present and other players: overlap area
   (1 = identical) and KL(source || reference). Real Past vs real Present = drift.
3. Per clip: overlap with Past minus overlap with Present (positive = more Past-like).

Outputs: ``results/P01/style.csv``, ``style_clips.csv``, ``style_<feature>.png``, ``style_overlap.png``.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from duet.config import Config, load_config, setup_logging
from duet.evaluate.features import BIN_LABELS, FEATURES, feature_hists, normalize, pool
from duet.preprocess import PAST_TRAIN, PAST_VALID, PRESENT, ProcessedSession, list_participants, load_processed_sessions
from duet.tokens import Note, write_midi

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- metrics


def overlap_area(p: np.ndarray, q: np.ndarray) -> float:
    """Sum of bin-wise minima of two normalized histograms (1 = identical, 0 = disjoint)."""
    return float(np.minimum(normalize(p), normalize(q)).sum())


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-4) -> float:
    """KL(p || q) with additive smoothing so empty bins don't blow up."""
    p = normalize(normalize(p) + eps)
    q = normalize(normalize(q) + eps)
    return float(np.sum(p * np.log(p / q)))


# --------------------------------------------------------------------------- clip I/O


def _notes_to_rows(notes: Sequence[Note]) -> list[list]:
    return [[round(n.onset_s, 4), round(n.dur_s, 4), n.pitch, n.velocity] for n in notes]


def _rows_to_notes(rows) -> list[Note]:
    return [Note(float(a), float(b), int(c), int(d)) for a, b, c, d in rows]


def generated_path(cfg: Config, participant: str, model: str) -> Path:
    return cfg.path("results_dir") / participant / "generated" / f"{model.replace(':', '_')}.json"


def save_clips(path: Path, participant: str, model: str, clips: list[dict], write_mid: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"participant": participant, "model": model, "clips": clips}))
    if write_mid:
        mdir = path.with_suffix("")
        for i, c in enumerate(clips):
            write_midi({"prompt": _rows_to_notes(c["prompt"]), model: _rows_to_notes(c["notes"])}, mdir / f"clip_{i:03d}.mid", bpm=c["bpm"])


def load_clips(cfg: Config, participant: str, model: str) -> list[dict]:
    """Clips with ``notes``/``prompt`` as :class:`Note` lists (times relative to the continuation start)."""
    path = generated_path(cfg, participant, model)
    if not path.exists():
        return []
    clips = json.loads(path.read_text())["clips"]
    for c in clips:
        c["notes"] = _rows_to_notes(c["notes"])
        c["prompt"] = _rows_to_notes(c["prompt"])
    return clips


# --------------------------------------------------------------------------- generation


def sample_prompts(sessions: Sequence[ProcessedSession], n: int, prompt_s: float, cont_s: float, seed: int = 0) -> list[tuple[ProcessedSession, float]]:
    """``n`` (session, t) pairs with enough material before and after ``t``; t on a beat."""
    rng = random.Random(seed)
    usable = [s for s in sessions if s.notes and s.notes[-1].onset_s > prompt_s + cont_s]
    if not usable:
        return []
    out = []
    for _ in range(n * 20):
        if len(out) >= n:
            break
        s = rng.choice(usable)
        beat = 60.0 / s.bpm
        t = round(rng.uniform(prompt_s, s.notes[-1].onset_s - cont_s) / beat) * beat
        if sum(1 for x in s.notes if t - prompt_s <= x.onset_s < t) >= 4:
            out.append((s, t))
    return out


def generate_clips(cfg: Config, participant: str, models: Sequence[str], device: Optional[str] = None) -> dict[str, list[dict]]:
    """Generate continuations for every model (plus ``real``) and save them."""
    from duet.model import load_backend

    ec = cfg.evaluate
    periods = {"valid": [PAST_VALID], "present": [PRESENT], "both": [PAST_VALID, PRESENT]}[ec.prompt_source]
    sources = load_processed_sessions(cfg.path("processed_dir"), participant, periods)
    prompts = sample_prompts(sources, ec.n_continuations, ec.prompt_s, ec.continuation_s, ec.seed)
    if not prompts:
        raise RuntimeError(f"no usable prompt windows for {participant} in periods {periods}")
    log.info("%d prompts of %.0f s from %s sessions", len(prompts), ec.prompt_s, "/".join(periods))

    def base_clip(s: ProcessedSession, t: float) -> dict:
        prompt = [n.shifted(-t) for n in s.notes if t - ec.prompt_s <= n.onset_s < t]
        real = [n.shifted(-t) for n in s.notes if t <= n.onset_s < t + ec.continuation_s]
        return {"session": s.stem, "period": s.period, "t": t, "bpm": s.bpm, "prompt": prompt, "real": real}

    clips0 = [base_clip(s, t) for s, t in prompts]
    out: dict[str, list[dict]] = {"real": [{**c, "notes": c["real"]} for c in clips0]}
    for model in models:
        cfg.model.history_s = ec.prompt_s
        backend = load_backend(model, cfg, participant, device)
        clips = []
        for i, c in enumerate(clips0):
            gen = backend.continue_notes([n.shifted(ec.prompt_s) for n in c["prompt"]], ec.prompt_s, ec.prompt_s + ec.continuation_s,
                                         top_p=cfg.model.top_p, seed=ec.seed + i)
            clips.append({**c, "notes": [n.shifted(-ec.prompt_s) for n in gen]})
        out[model] = clips
        log.info("%s: %d clips, %.1f notes/clip", model, len(clips), np.mean([len(c["notes"]) for c in clips]))
        del backend
    for model, clips in out.items():
        rows = [{k: (_notes_to_rows(v) if k in ("prompt", "notes") else v) for k, v in c.items() if k != "real"} for c in clips]
        save_clips(generated_path(cfg, participant, model), participant, model, rows)
    return out


# --------------------------------------------------------------------------- analysis


def session_hists(sessions: Sequence[ProcessedSession], beats_per_bar: int = 4) -> list[dict[str, np.ndarray]]:
    return [feature_hists(s.notes, s.bpm, beats_per_bar) for s in sessions if s.notes]


def clip_hists(clips: Sequence[dict], cont_s: float, beats_per_bar: int = 4) -> list[dict[str, np.ndarray]]:
    return [feature_hists(c["notes"], c["bpm"], beats_per_bar, 0.0, cont_s) for c in clips]


def compare(sources: dict[str, dict[str, np.ndarray]], references: dict[str, dict[str, np.ndarray]]) -> list[dict]:
    rows = []
    for sname, sh in sources.items():
        for rname, rh in references.items():
            if sname == rname or not sh or not rh:
                continue
            for f in FEATURES:
                rows.append({"source": sname, "reference": rname, "feature": f,
                             "overlap": overlap_area(sh[f], rh[f]), "kl": kl_divergence(sh[f], rh[f])})
    return rows


def plot_features(pooled: dict[str, dict[str, np.ndarray]], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [k for k in pooled if pooled[k]]
    for f in FEATURES:
        fig, ax = plt.subplots(figsize=(8, 3.2))
        width = 0.8 / max(len(names), 1)
        x = np.arange(len(BIN_LABELS[f]))
        for i, name in enumerate(names):
            ax.bar(x + i * width - 0.4 + width / 2, pooled[name][f], width, label=name)
        ax.set_xticks(x)
        ax.set_xticklabels(BIN_LABELS[f], fontsize=7)
        ax.set_title(f)
        ax.set_ylabel("share")
        ax.legend(fontsize=7, ncol=len(names))
        fig.tight_layout()
        fig.savefig(out_dir / f"style_{f}.png", dpi=120)
        plt.close(fig)


def plot_overlap(rows: list[dict], out_dir: Path, sources: Sequence[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    refs = ["past", "present", "others"]
    fig, axes = plt.subplots(1, len(FEATURES), figsize=(12, 3), sharey=True)
    for ax, f in zip(axes, FEATURES):
        for j, ref in enumerate(refs):
            vals = [next((r["overlap"] for r in rows if r["source"] == s and r["reference"] == ref and r["feature"] == f), np.nan) for s in sources]
            ax.bar(np.arange(len(sources)) + (j - 1) * 0.27, vals, 0.27, label=ref)
        ax.set_xticks(np.arange(len(sources)))
        ax.set_xticklabels(sources, rotation=30, fontsize=8)
        ax.set_title(f)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("overlap area")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "style_overlap.png", dpi=120)
    plt.close(fig)


def analyse(cfg: Config, participant: str, models: Sequence[str]) -> list[dict]:
    import pandas as pd

    ec = cfg.evaluate
    bpb = cfg.tempo.beats_per_bar
    sessions = load_processed_sessions(cfg.path("processed_dir"), participant)
    past = [s for s in sessions if s.period == PAST_TRAIN]
    present = [s for s in sessions if s.period == PRESENT]
    others = [s for p in list_participants(cfg.path("processed_dir")) if p != participant for s in load_processed_sessions(cfg.path("processed_dir"), p)]
    refs = {"past": pool(session_hists(past, bpb)), "present": pool(session_hists(present, bpb)), "others": pool(session_hists(others, bpb))}

    srcs: dict[str, dict] = {}
    per_clip: dict[str, list[dict]] = {}
    for m in ["real", *models]:
        clips = load_clips(cfg, participant, m)
        if not clips:
            log.warning("No generated clips for model %s (run without --skip-generate)", m)
            continue
        hs = clip_hists(clips, ec.continuation_s, bpb)
        srcs[m] = pool(hs)
        per_clip[m] = [{"model": m, "clip": i, "session": c["session"], "period": c["period"], "n_notes": len(c["notes"]),
                        **{f"{f}_past": overlap_area(h[f], refs["past"][f]) if refs["past"] else np.nan for f in FEATURES},
                        **{f"{f}_present": overlap_area(h[f], refs["present"][f]) if refs["present"] else np.nan for f in FEATURES}}
                       for i, (c, h) in enumerate(zip(clips, hs))]

    rows = compare(srcs, refs)
    if refs["past"] and refs["present"]:  # drift of the real player
        rows += [{"source": "real_past", "reference": "present", "feature": f, "overlap": overlap_area(refs["past"][f], refs["present"][f]),
                  "kl": kl_divergence(refs["past"][f], refs["present"][f])} for f in FEATURES]
    out_dir = cfg.path("results_dir") / participant
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "style.csv", index=False)
    clip_df = pd.DataFrame([r for v in per_clip.values() for r in v])
    if not clip_df.empty:
        for f in FEATURES:
            clip_df[f"{f}_past_minus_present"] = clip_df[f"{f}_past"] - clip_df[f"{f}_present"]
        clip_df.to_csv(out_dir / "style_clips.csv", index=False)
    plot_features({**{f"real {k}": v for k, v in refs.items()}, **{k: v for k, v in srcs.items() if k != "real"}}, out_dir)
    plot_overlap(rows, out_dir, [s for s in srcs] + (["real_past"] if refs["present"] else []))

    if not df.empty:
        summary = df.pivot_table(index=["source", "reference"], columns="feature", values="overlap").round(3)
        log.info("Overlap area (higher = more similar):\n%s", summary.to_string())
    if not clip_df.empty:
        cols = [f"{f}_past_minus_present" for f in FEATURES]
        log.info("Per-clip overlap(past) - overlap(present), mean by model:\n%s", clip_df.groupby("model")[cols].mean().round(3).to_string())
    log.info("Wrote %s", out_dir / "style.csv")
    return rows


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Past vs Present vs Base style similarity.")
    parser.add_argument("--participant", required=True)
    parser.add_argument("--models", default="personal,base", help="comma-separated model specs (personal, base, other:P03, path)")
    parser.add_argument("--n", type=int, default=None, help="number of continuations (default: config)")
    parser.add_argument("--skip-generate", action="store_true", help="reuse clips saved in results/<P>/generated/")
    parser.add_argument("--device", default=None, choices=["auto", "mps", "cpu"])
    parser.add_argument("--config", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    cfg = load_config(args.config)
    if args.n:
        cfg.evaluate.n_continuations = args.n
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not args.skip_generate:
        generate_clips(cfg, args.participant, models, args.device)
    analyse(cfg, args.participant, models)


if __name__ == "__main__":
    main()
