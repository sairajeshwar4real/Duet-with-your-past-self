"""Fine-tune the Anticipatory Music Transformer on a participant's Past sequences.

Example::

    python -m duet.finetune --participant P01            # full fine-tune, lr 1e-4
    python -m duet.finetune --participant P01 --lora     # LoRA on attention, lr 5e-4

Reads ``data/processed/P01/{train,valid}.txt`` and writes the model (or LoRA adapter)
to ``models/P01/``, plus ``metrics.json`` (train/valid loss curves) and ``loss.png``.
Early stopping on validation loss; optionally mixes in base-style sequences
(``--mix-path``/``--mix-ratio``) to limit forgetting.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Optional, Sequence

import torch
from torch.utils.data import Dataset

from duet.config import Config, load_config, setup_logging
from duet.preprocess import read_sequences

log = logging.getLogger(__name__)

# GPT-2 attention projections only (the MLP also has a ``c_proj``; we leave it frozen).
LORA_TARGET_REGEX = r".*\.attn\.(c_attn|c_proj)$"
META_FILE = "duet_meta.json"


def pick_device(pref: str = "auto") -> str:
    """``auto`` -> mps if available, else cpu."""
    if pref == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if pref == "mps" and not torch.backends.mps.is_available():
        log.warning("MPS requested but not available; falling back to CPU")
        return "cpu"
    return pref


class SequenceDataset(Dataset):
    """Token sequences for causal LM training (labels = inputs).

    Shorter sequences are right-padded to the longest one; padding is masked out of
    attention and ignored in the loss (label -100).
    """

    def __init__(self, seqs: Sequence[Sequence[int]], pad_id: int = 0) -> None:
        if not seqs:
            raise ValueError("empty dataset")
        length = max(len(s) for s in seqs)
        self.data = torch.full((len(seqs), length), pad_id, dtype=torch.long)
        self.mask = torch.zeros((len(seqs), length), dtype=torch.long)
        for i, s in enumerate(seqs):
            self.data[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            self.mask[i, : len(s)] = 1

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        x, m = self.data[i], self.mask[i]
        return {"input_ids": x, "labels": x.masked_fill(m == 0, -100), "attention_mask": m}


def mix_sequences(personal: list[list[int]], base: list[list[int]], ratio: float, seed: int = 0) -> list[list[int]]:
    """Add ``ratio * len(personal)`` base-style sequences (sampled with replacement if needed)."""
    n = int(round(ratio * len(personal)))
    if n <= 0 or not base:
        return list(personal)
    rng = random.Random(seed)
    extra = rng.sample(base, n) if n <= len(base) else [rng.choice(base) for _ in range(n)]
    mixed = list(personal) + extra
    rng.shuffle(mixed)
    return mixed


def apply_lora(model, r: int, alpha: int, dropout: float):
    from peft import LoraConfig, get_peft_model

    lcfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=LORA_TARGET_REGEX,
                      fan_in_fan_out=True, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log.info("LoRA: %d / %d trainable parameters (%.2f%%)", trainable, total, 100 * trainable / total)
    return model


def extract_curves(log_history: list[dict]) -> dict[str, list[dict]]:
    train = [{"step": h["step"], "epoch": h.get("epoch"), "loss": h["loss"]} for h in log_history if "loss" in h]
    valid = [{"step": h["step"], "epoch": h.get("epoch"), "eval_loss": h["eval_loss"]} for h in log_history if "eval_loss" in h]
    return {"train": train, "valid": valid}


def plot_curves(curves: dict[str, list[dict]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.5))
    if curves["train"]:
        ax.plot([c["step"] for c in curves["train"]], [c["loss"] for c in curves["train"]], label="train")
    if curves["valid"]:
        ax.plot([c["step"] for c in curves["valid"]], [c["eval_loss"] for c in curves["valid"]], "o-", label="valid")
    ax.set_xlabel("step")
    ax.set_ylabel("cross-entropy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def finetune(
    cfg: Config,
    participant: str,
    lora: Optional[bool] = None,
    base_model: Optional[str] = None,
    data_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    device: Optional[str] = None,
    max_steps: Optional[int] = None,
    mix_path: Optional[str] = None,
    mix_ratio: Optional[float] = None,
) -> dict:
    """Fine-tune and save; returns the metrics dict that is also written to ``metrics.json``."""
    from transformers import AutoModelForCausalLM, EarlyStoppingCallback, Trainer, TrainingArguments, set_seed

    fc = cfg.finetune
    lora = fc.lora if lora is None else lora
    base_model = base_model or cfg.model.base_model
    data_dir = Path(data_dir) if data_dir else cfg.path("processed_dir") / participant
    out_dir = Path(out_dir) if out_dir else cfg.path("models_dir") / participant
    device = pick_device(device or cfg.model.device)
    mix_path = mix_path if mix_path is not None else fc.base_mix_path
    mix_ratio = mix_ratio if mix_ratio is not None else fc.base_mix_ratio
    set_seed(fc.seed)

    train_seqs = read_sequences(data_dir / "train.txt")
    valid_path = data_dir / "valid.txt"
    valid_seqs = read_sequences(valid_path) if valid_path.exists() else []
    if mix_path and mix_ratio > 0:
        base_seqs = read_sequences(mix_path)
        train_seqs = mix_sequences(train_seqs, base_seqs, mix_ratio, fc.seed)
        log.info("Mixed in base-style sequences: %d training sequences total", len(train_seqs))
    train_ds = SequenceDataset(train_seqs)
    valid_ds = SequenceDataset(valid_seqs) if valid_seqs else None
    log.info("Fine-tuning %s on %d train / %d valid sequences (%s, device=%s)",
             base_model, len(train_ds), len(valid_ds) if valid_ds else 0, "LoRA" if lora else "full", device)

    model = AutoModelForCausalLM.from_pretrained(base_model)
    if lora:
        model = apply_lora(model, fc.lora_r, fc.lora_alpha, fc.lora_dropout)
    lr = fc.lr_lora if lora else fc.lr_full

    steps_per_epoch = max(1, len(train_ds) // (fc.batch_size * fc.grad_accum))
    eval_steps = max(1, steps_per_epoch * fc.eval_every_epochs)
    has_valid = valid_ds is not None
    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=fc.batch_size,
        per_device_eval_batch_size=fc.batch_size,
        gradient_accumulation_steps=fc.grad_accum,
        learning_rate=lr,
        num_train_epochs=fc.epochs,
        max_steps=max_steps if max_steps else -1,
        warmup_steps=fc.warmup_ratio,  # transformers>=5: a float in [0, 1) is a ratio of total steps
        weight_decay=fc.weight_decay,
        lr_scheduler_type="cosine",
        logging_steps=max(1, min(10, steps_per_epoch)),
        eval_strategy="steps" if has_valid else "no",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2,
        load_best_model_at_end=has_valid,
        metric_for_best_model="eval_loss" if has_valid else None,
        greater_is_better=False,
        report_to="none",
        use_cpu=(device == "cpu"),
        dataloader_pin_memory=False,
        seed=fc.seed,
    )
    callbacks = [EarlyStoppingCallback(early_stopping_patience=fc.early_stopping_patience)] if has_valid else []
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=valid_ds, callbacks=callbacks)
    trainer.train()

    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(out_dir))
    meta = {"participant": participant, "base_model": base_model, "lora": bool(lora), "backend": "anticipation"}
    (out_dir / META_FILE).write_text(json.dumps(meta, indent=2))

    curves = extract_curves(trainer.state.log_history)
    best = min((c["eval_loss"] for c in curves["valid"]), default=None)
    metrics = {
        **meta,
        "learning_rate": lr,
        "n_train": len(train_ds),
        "n_valid": len(valid_ds) if valid_ds else 0,
        "best_eval_loss": best,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "global_step": trainer.state.global_step,
        **curves,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_curves(curves, out_dir / "loss.png")
    log.info("Saved %s model to %s (best valid loss: %s)", "LoRA" if lora else "full", out_dir, best)
    return metrics


def finetune_remi(cfg: Config, participant: Optional[str], from_scratch: bool, midi_dir: Optional[str], base_model: Optional[str],
                  out_dir: Optional[Path], device: str, max_steps: Optional[int]) -> dict:
    """REMI fallback: pretrain from scratch on a MIDI folder (e.g. MAESTRO) or fine-tune on Past sessions."""
    from duet.preprocess import PAST_TRAIN, PAST_VALID, augment_transpositions, load_processed_sessions
    from duet.remi import train_remi
    from duet.tokens import read_midi_notes

    rc, fc, pc = cfg.model.remi, cfg.finetune, cfg.preprocess
    if from_scratch:
        files = sorted(p for ext in ("*.mid", "*.midi", "*.MID") for p in cfg.resolve(midi_dir or rc.maestro_dir).rglob(ext))
        if not files:
            raise FileNotFoundError(f"no MIDI files under {midi_dir or rc.maestro_dir}")
        tracks = [(read_midi_notes(f), cfg.tempo.bpm) for f in files]
        n_valid = max(1, len(tracks) // 20)
        train, valid = tracks[n_valid:], tracks[:n_valid]
        init_from, out = None, out_dir or (cfg.path("models_dir") / "remi_base")
        lr = 3e-4
    else:
        if not participant:
            raise ValueError("--participant is required unless --from-scratch")
        sessions = load_processed_sessions(cfg.path("processed_dir"), participant)
        train = [(t, s.bpm) for s in sessions if s.period == PAST_TRAIN
                 for t in augment_transpositions(s.notes, pc.transpose_min, pc.transpose_max, pc.pitch_min, pc.pitch_max)]
        valid = [(s.notes, s.bpm) for s in sessions if s.period == PAST_VALID]
        init_from = base_model or str(cfg.resolve(rc.model_path))
        out = out_dir or (cfg.path("models_dir") / participant)
        lr = fc.lr_full
    return train_remi(train, valid, Path(out), rc.n_layer, rc.n_embd, rc.n_head, rc.context, init_from, lr, fc.epochs,
                      fc.batch_size, device, max_steps, fc.early_stopping_patience)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Fine-tune the base model on a participant's Past sessions.")
    parser.add_argument("--participant", default=None)
    parser.add_argument("--lora", action="store_true", default=None, help="LoRA on GPT-2 attention instead of full fine-tuning")
    parser.add_argument("--base-model", default=None, help="HF name or path (default: config model.base_model)")
    parser.add_argument("--backend", default=None, choices=["anticipation", "remi"], help="default: config model.backend")
    parser.add_argument("--from-scratch", action="store_true", help="REMI only: pretrain a new model on --midi-dir")
    parser.add_argument("--midi-dir", default=None, help="REMI pretraining corpus (default: config model.remi.maestro_dir)")
    parser.add_argument("--device", default=None, choices=["auto", "mps", "cpu"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None, help="override the learning rate")
    parser.add_argument("--max-steps", type=int, default=None, help="stop after this many optimizer steps (debugging)")
    parser.add_argument("--mix-path", default=None, help="file of base-style sequences to mix in")
    parser.add_argument("--mix-ratio", type=float, default=None, help="base sequences as a fraction of the personal set")
    parser.add_argument("--out", default=None, help="output dir (default: models/<participant>)")
    parser.add_argument("--config", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    cfg = load_config(args.config)
    if args.epochs:
        cfg.finetune.epochs = args.epochs
    if args.lr:
        cfg.finetune.lr_full = cfg.finetune.lr_lora = args.lr
    out = Path(args.out) if args.out else None
    if (args.backend or cfg.model.backend) == "remi":
        finetune_remi(cfg, args.participant, args.from_scratch, args.midi_dir, args.base_model, out,
                      pick_device(args.device or cfg.model.device), args.max_steps)
        return
    if not args.participant:
        parser.error("--participant is required")
    finetune(cfg, args.participant, lora=args.lora, base_model=args.base_model, out_dir=out,
             device=args.device, max_steps=args.max_steps, mix_path=args.mix_path, mix_ratio=args.mix_ratio)


if __name__ == "__main__":
    main()
