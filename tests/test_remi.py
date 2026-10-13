"""REMI fallback backend with a tiny random GPT-2 (no downloads)."""
import pytest

pytest.importorskip("miditok")

from duet.remi import RemiBackend, build_remi_sequences, encode_notes, make_tokenizer, train_remi
from duet.tokens import Note

from .conftest import random_notes


@pytest.fixture(scope="module")
def tok():
    return make_tokenizer()


def test_encode_and_sequences(tok):
    notes = random_notes(40, seed=0, step=0.5)  # 8th notes at 60 bpm
    ids = encode_notes(tok, notes, bpm=60)
    assert ids.count(tok["Bar_None"]) == 5  # 20 s at 60 bpm in 4/4 = 5 bars
    late = encode_notes(tok, [Note(8.5, 0.5, 60)], bpm=60)  # starts in bar 2 (0-based)
    assert late[:3] == [tok["Bar_None"]] * 3  # empty leading bars are encoded: the sampler's bar count relies on it
    seqs = build_remi_sequences(tok, [(notes, 60)] * 20, context=64)
    assert seqs and all(len(s) == 64 for s in seqs)


def test_remi_backend_masks(tok):
    from transformers import GPT2Config, GPT2LMHeadModel

    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_positions=256, n_embd=32, n_layer=1, n_head=2)).eval()
    b = RemiBackend(model, tok, bpm=120, history_s=4.0, context=256)
    hist = random_notes(16, seed=1, step=0.25)
    found = []
    for seed in range(6):
        out = b.continue_notes(hist, 4.3, 8.0, top_p=1.0, pitch_range=(40, 50), seed=seed)
        found += out
        assert all(4.3 <= n.onset_s < 8.0 and 40 <= n.pitch <= 50 for n in out)
    assert found


@pytest.mark.slow
def test_train_remi_smoke(tmp_path):
    tracks = [(random_notes(200, seed=s, step=0.25), 120) for s in range(4)]
    m = train_remi(tracks, tracks[:1], tmp_path / "remi", n_layer=1, n_embd=32, n_head=2, context=128, epochs=1, batch_size=4, max_steps=2)
    assert (tmp_path / "remi" / "tokenizer.json").exists() and m["n_train"] > 0
    b = RemiBackend.from_pretrained(tmp_path / "remi", bpm=120)
    b.continue_notes(tracks[0][0], 10.0, 12.0, seed=0)
