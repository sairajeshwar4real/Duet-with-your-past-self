"""Shared synthetic-data helpers. No hardware and no model downloads are needed."""
from __future__ import annotations

import random
from pathlib import Path

import pytest

from duet.tokens import Note


def random_notes(n: int = 50, seed: int = 0, start: float = 0.0, step: float = 0.25, pitch_lo: int = 48, pitch_hi: int = 84) -> list[Note]:
    """A simple random melody on a fixed step grid."""
    rng = random.Random(seed)
    return [Note(start + i * step, step * 0.9, rng.randint(pitch_lo, pitch_hi), rng.randint(40, 110)) for i in range(n)]


def write_session_midi(path: Path, notes: list[Note], bpm: float = 90.0, pedal: list[tuple[float, int]] | None = None) -> Path:
    """Write a one-track piano MIDI file, optionally with sustain-pedal CC64 events."""
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    inst = pretty_midi.Instrument(program=0)
    for n in notes:
        inst.notes.append(pretty_midi.Note(velocity=n.velocity, pitch=n.pitch, start=n.onset_s, end=n.onset_s + n.dur_s))
    for t, v in pedal or []:
        inst.control_changes.append(pretty_midi.ControlChange(number=64, value=v, time=t))
    pm.instruments.append(inst)
    path.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(path))
    return path


@pytest.fixture
def melody() -> list[Note]:
    return random_notes(60, seed=1)


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory) -> Path:
    """A tiny randomly initialised GPT-2 with the real anticipation VOCAB_SIZE, saved to disk."""
    import torch
    from anticipation.vocab import VOCAB_SIZE
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=VOCAB_SIZE, n_positions=1024, n_embd=32, n_layer=2, n_head=2)
    model = GPT2LMHeadModel(cfg)
    path = tmp_path_factory.mktemp("tiny_gpt2")
    model.save_pretrained(str(path))
    return path
