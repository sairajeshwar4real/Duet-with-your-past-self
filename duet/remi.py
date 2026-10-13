"""Fallback backend: a small GPT-2 trained from scratch on MAESTRO with MidiTok REMI tokens.

Selected with ``model.backend: remi`` in ``config.yaml`` (or automatically when a model
directory's ``duet_meta.json`` says ``"backend": "remi"``). Pretrain on MAESTRO, then
fine-tune on a participant's Past sessions::

    python -m duet.finetune --backend remi --from-scratch --midi-dir data/maestro --out models/remi_base
    python -m duet.finetune --backend remi --participant P01 --base-model models/remi_base

REMI encodes time as ``Bar`` / ``Position`` tokens on the beat grid, so the jam's fixed
tempo maps directly onto it. The sampler tracks bar/position while generating and masks
pitches outside ``pitch_range`` and positions earlier than the requested start.
"""
from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn.functional as F

from duet.model import Backend, _history_velocity, _Stepper
from duet.tokens import Note, sort_notes

log = logging.getLogger(__name__)

TOKENIZER_FILE = "tokenizer.json"
TPQ = 480


def make_tokenizer():
    """REMI with 8 positions per beat, 16 velocity bins, piano range, no tempo/time-signature tokens."""
    from miditok import REMI, TokenizerConfig

    return REMI(TokenizerConfig(
        pitch_range=(21, 109), beat_res={(0, 4): 8, (4, 12): 4}, num_velocities=16,
        use_tempos=False, use_time_signatures=False, use_programs=False, use_chords=False, use_rests=False,
        special_tokens=["PAD", "BOS", "EOS", "MASK"],
    ))


def load_tokenizer(model_dir: str | Path):
    from miditok import REMI

    path = Path(model_dir) / TOKENIZER_FILE
    return REMI(params=path) if path.exists() else make_tokenizer()


def notes_to_score(notes: Sequence[Note], bpm: float, origin_s: float = 0.0):
    """Notes (seconds) -> symusic Score in ticks at ``bpm`` with time 0 at ``origin_s``."""
    import symusic

    ticks_per_s = TPQ * bpm / 60.0
    score = symusic.Score(TPQ)
    track = symusic.Track(program=0, is_drum=False)
    for n in sort_notes(notes):
        start = int(round((n.onset_s - origin_s) * ticks_per_s))
        dur = max(1, int(round(n.dur_s * ticks_per_s)))
        track.notes.append(symusic.Note(start, dur, int(n.pitch), int(n.velocity)))
    score.tracks.append(track)
    return score


def encode_notes(tokenizer, notes: Sequence[Note], bpm: float, origin_s: float = 0.0) -> list[int]:
    if not notes:
        return []
    seq = tokenizer.encode(notes_to_score(notes, bpm, origin_s))
    seq = seq[0] if isinstance(seq, list) else seq
    return list(seq.ids)


def build_remi_sequences(tokenizer, tracks: Sequence[tuple[Sequence[Note], float]], context: int) -> list[list[int]]:
    """Concatenate ``BOS + tokens + EOS`` per track and cut into ``context``-length chunks."""
    bos, eos = tokenizer["BOS_None"], tokenizer["EOS_None"]
    stream: list[int] = []
    for notes, bpm in tracks:
        ids = encode_notes(tokenizer, notes, bpm)
        if ids:
            stream += [bos] + ids + [eos]
    return [stream[i : i + context] for i in range(0, len(stream) - context + 1, context)]


class _RemiVocab:
    """Token-id groups and parsed values for fast masking."""

    def __init__(self, tokenizer) -> None:
        self.size = len(tokenizer)
        self.bar = tokenizer["Bar_None"]
        self.eos = tokenizer["EOS_None"]
        self.special = [tokenizer[t] for t in ("PAD_None", "BOS_None", "MASK_None")]
        self.pitch: dict[int, int] = {}
        self.position: dict[int, int] = {}
        self.velocity: dict[int, int] = {}
        self.duration: dict[int, float] = {}
        for tok, i in tokenizer.vocab.items():
            kind, _, val = tok.partition("_")
            if kind == "Pitch":
                self.pitch[i] = int(val)
            elif kind == "Position":
                self.position[i] = int(val)
            elif kind == "Velocity":
                self.velocity[i] = int(val)
            elif kind == "Duration":
                a, b, c = (int(x) for x in val.split("."))
                self.duration[i] = a + b / c
        self.res = max(tokenizer.config.beat_res.values())


class RemiBackend(Backend):
    """REMI GPT-2 with bar/position tracking and pitch/start masks."""

    name = "remi"

    def __init__(self, model, tokenizer, bpm: float = 90.0, beats_per_bar: int = 4, history_s: float = 20.0, top_p: float = 0.95, context: int = 1024) -> None:
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.v = _RemiVocab(tokenizer)
        self.bpm = bpm
        self.beats_per_bar = beats_per_bar
        self.history_s = history_s
        self.top_p = top_p
        self.context = context

    @classmethod
    def from_pretrained(cls, path: str | Path, device: str = "cpu", **kw) -> "RemiBackend":
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(str(path)).to(device).eval()
        return cls(model, load_tokenizer(path), context=model.config.n_positions, **kw)

    @property
    def beat_s(self) -> float:
        return 60.0 / self.bpm

    @property
    def bar_s(self) -> float:
        return self.beat_s * self.beats_per_bar

    @torch.no_grad()
    def continue_notes(self, history_notes, start_s, end_s, top_p=None, instrument=0, pitch_range=None, max_notes=None,
                       time_budget_s=None, on_note=None, should_stop=None, seed=None, velocity=None) -> list[Note]:
        t_start = time.perf_counter()
        v = self.v
        top_p = self.top_p if top_p is None else top_p
        lo, hi = pitch_range if pitch_range is not None else (0, 127)
        window_start = math.floor(max(0.0, start_s - self.history_s) / self.bar_s) * self.bar_s
        hist = [n for n in history_notes if window_start <= n.onset_s < start_s]
        vel_default = velocity if velocity is not None else _history_velocity(hist)
        ids = [self.tokenizer["BOS_None"]] + encode_notes(self.tokenizer, hist, self.bpm, window_start)

        # bar index of the last Bar token, then pad with Bar tokens up to the start bar
        bar = sum(1 for t in ids if t == v.bar) - 1
        start_bar = int((start_s - window_start) // self.bar_s)
        while bar < start_bar:
            ids.append(v.bar)
            bar += 1
        start_pos = int(round(((start_s - window_start) - start_bar * self.bar_s) / self.beat_s * v.res))
        pos = 0
        positions_per_bar = self.beats_per_bar * v.res

        # static masks
        bad = torch.zeros(v.size, dtype=torch.bool)
        bad[v.special] = True
        for i, p in v.pitch.items():
            if not lo <= p <= hi:
                bad[i] = True
        for i, p in v.position.items():
            if p >= positions_per_bar:
                bad[i] = True

        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        stepper = _Stepper(self.model)
        ids = ids[-(self.context - 1):]
        logits = stepper.reset(ids)
        out: list[Note] = []
        cur_pitch: Optional[int] = None
        cur_vel = vel_default
        reason = "end_time"
        n_tokens = len(ids)
        while True:
            if time_budget_s is not None and time.perf_counter() - t_start > time_budget_s:
                reason = "time_budget"
                break
            if should_stop is not None and should_stop():
                reason = "cancelled"
                break
            lg = logits.clone()
            lg[bad] = -float("inf")
            if bar == start_bar:  # nothing before the requested start
                for i, p in v.position.items():
                    if p < max(start_pos, pos):
                        lg[i] = -float("inf")
            else:
                for i, p in v.position.items():
                    if p < pos:
                        lg[i] = -float("inf")
            if top_p < 1.0:
                from anticipation.sample import nucleus

                lg = nucleus(lg, top_p)
            tok = int(torch.multinomial(F.softmax(lg, dim=-1), 1, generator=gen))
            if tok == v.eos:
                reason = "eos"
                break
            if tok == v.bar:
                bar += 1
                pos = 0
                if window_start + bar * self.bar_s >= end_s:
                    break
            elif tok in v.position:
                pos = v.position[tok]
                if window_start + bar * self.bar_s + pos / v.res * self.beat_s >= end_s:
                    break
            elif tok in v.pitch:
                cur_pitch = v.pitch[tok]
            elif tok in v.velocity:
                cur_vel = v.velocity[tok] if velocity is None else velocity
            elif tok in v.duration and cur_pitch is not None:
                onset = window_start + bar * self.bar_s + pos / v.res * self.beat_s
                if onset >= start_s:
                    n = Note(onset, v.duration[tok] * self.beat_s, cur_pitch, cur_vel)
                    out.append(n)
                    if on_note:
                        on_note(n)
                cur_pitch = None
                if max_notes is not None and len(out) >= max_notes:
                    reason = "max_notes"
                    break
            n_tokens += 1
            if n_tokens >= self.context:
                keep = stepper.full[-(self.context // 2):] + [tok]
                logits = stepper.reset(keep)
                n_tokens = len(keep)
            else:
                logits = stepper.feed([tok])
        self.last_stats = {"elapsed_s": time.perf_counter() - t_start, "n_notes": len(out), "stop_reason": reason,
                           "n_forward": stepper.n_forward, "window_start_s": window_start}
        return out


def train_remi(
    tracks_train: Sequence[tuple[Sequence[Note], float]],
    tracks_valid: Sequence[tuple[Sequence[Note], float]],
    out_dir: Path,
    n_layer: int = 6,
    n_embd: int = 384,
    n_head: int = 6,
    context: int = 1024,
    init_from: Optional[str] = None,
    lr: float = 3e-4,
    epochs: int = 10,
    batch_size: int = 8,
    device: str = "cpu",
    max_steps: Optional[int] = None,
    patience: int = 2,
) -> dict:
    """Train a REMI GPT-2 from scratch (``init_from=None``) or continue from a checkpoint."""
    from transformers import AutoModelForCausalLM, EarlyStoppingCallback, GPT2Config, GPT2LMHeadModel, Trainer, TrainingArguments

    from duet.finetune import META_FILE, SequenceDataset, extract_curves, plot_curves

    tokenizer = load_tokenizer(init_from) if init_from else make_tokenizer()
    if init_from:
        model = AutoModelForCausalLM.from_pretrained(init_from)
        context = model.config.n_positions
    else:
        model = GPT2LMHeadModel(GPT2Config(vocab_size=len(tokenizer), n_positions=context, n_embd=n_embd, n_layer=n_layer, n_head=n_head,
                                           bos_token_id=tokenizer["BOS_None"], eos_token_id=tokenizer["EOS_None"]))
    log.info("REMI GPT-2: %.1fM parameters", sum(p.numel() for p in model.parameters()) / 1e6)
    train = build_remi_sequences(tokenizer, tracks_train, context)
    valid = build_remi_sequences(tokenizer, tracks_valid, context) if tracks_valid else []
    if not train:
        raise ValueError("not enough data for a single REMI training sequence")
    has_valid = bool(valid)
    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"), per_device_train_batch_size=batch_size, per_device_eval_batch_size=batch_size,
        learning_rate=lr, num_train_epochs=epochs, max_steps=max_steps or -1, warmup_steps=0.05, lr_scheduler_type="cosine",
        logging_steps=10, eval_strategy="epoch" if has_valid else "no", save_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=has_valid, metric_for_best_model="eval_loss" if has_valid else None, greater_is_better=False,
        report_to="none", use_cpu=(device == "cpu"), dataloader_pin_memory=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=SequenceDataset(train), eval_dataset=SequenceDataset(valid) if has_valid else None,
                      callbacks=[EarlyStoppingCallback(patience)] if has_valid else [])
    trainer.train()
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(out_dir))
    tokenizer.save(out_dir / TOKENIZER_FILE)
    curves = extract_curves(trainer.state.log_history)
    meta = {"backend": "remi", "init_from": init_from, "lora": False, "n_train": len(train), "n_valid": len(valid)}
    (out_dir / META_FILE).write_text(json.dumps(meta, indent=2))
    metrics = {**meta, "best_eval_loss": min((c["eval_loss"] for c in curves["valid"]), default=None), **curves}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_curves(curves, out_dir / "loss.png")
    return metrics
