"""Sampler masks and KV cache, using a tiny randomly initialised GPT-2 with the real VOCAB_SIZE.

A random model puts roughly uniform mass on future time tokens, so continuations jump
quickly towards ``end``; we use long windows so a handful of events get sampled.
"""
import pytest
import torch
from anticipation import ops
from anticipation.config import MAX_PITCH
from anticipation.vocab import CONTROL_OFFSET, NOTE_OFFSET, REST, TIME_OFFSET, VOCAB_SIZE

from duet.model import AnticipationBackend, DummyBackend, _Stepper, note_mask, sample_events
from duet.tokens import Note, notes_to_events

from .conftest import random_notes


@pytest.fixture(scope="module")
def tiny(tiny_model_dir):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(str(tiny_model_dir)).eval()


def test_note_mask():
    m = note_mask(instrument=0, pitch_range=(40, 45))
    assert m.shape == (VOCAB_SIZE,)
    assert m.sum() == 6 + 1  # 6 pitches + REST
    assert m[NOTE_OFFSET + 40] and m[NOTE_OFFSET + 45] and not m[NOTE_OFFSET + 46] and m[REST]
    m3 = note_mask(instrument=3, pitch_range=None, allow_rest=False)
    assert m3.sum() == 128 and m3[NOTE_OFFSET + 3 * MAX_PITCH]


def test_kv_cache_matches_full_recompute(tiny):
    prompt = [1] + notes_to_events(random_notes(30, seed=2))
    a, b = _Stepper(tiny, use_cache=True), _Stepper(tiny, use_cache=False)
    la, lb = a.reset(prompt[:40]), b.reset(prompt[:40])
    assert torch.allclose(la, lb, atol=1e-4)
    for tok in prompt[40:60]:
        la, lb = a.feed([tok]), b.feed([tok])
        assert torch.allclose(la, lb, atol=1e-4)


@pytest.mark.parametrize("use_cache", [True, False])
def test_sample_events_respects_masks_and_times(tiny, use_cache):
    prompt = ops.pad(notes_to_events(random_notes(20, seed=3, step=0.5)), 1000)
    for seed in range(4):
        g = torch.Generator().manual_seed(seed)
        new, stats = sample_events(tiny, prompt, 1000, 9900, top_p=1.0, instrument=0, pitch_range=(40, 45), generator=g, use_cache=use_cache)
        times = [t - TIME_OFFSET for t in new[0::3]]
        assert all(1000 <= t < 9900 for t in times)
        assert times == sorted(times)
        for note in new[2::3]:
            assert note == REST or NOTE_OFFSET + 40 <= note <= NOTE_OFFSET + 45
            assert note < CONTROL_OFFSET
        assert stats["n_notes"] == sum(1 for n in new[2::3] if n != REST)


def test_cache_and_no_cache_sample_identically(tiny):
    prompt = ops.pad(notes_to_events(random_notes(20, seed=4, step=0.5)), 1000)
    outs = []
    for use_cache in (True, False):
        g = torch.Generator().manual_seed(7)
        outs.append(sample_events(tiny, prompt, 1000, 9900, top_p=0.9, generator=g, use_cache=use_cache)[0])
    assert outs[0] == outs[1]


def test_instrument_mask(tiny):
    prompt = ops.pad(notes_to_events(random_notes(10, seed=5)), 500)
    new, _ = sample_events(tiny, prompt, 500, 9900, top_p=1.0, instrument=3, generator=torch.Generator().manual_seed(1))
    for note in new[2::3]:
        assert note == REST or (note - NOTE_OFFSET) // MAX_PITCH == 3


def test_max_notes_budget_and_context_trim(tiny):
    # a long prompt (> context) must be trimmed; generation with a tiny trim target forces rebuilds
    long_prompt = notes_to_events(random_notes(400, seed=6, step=0.2))
    end_prompt = ops.max_time(long_prompt, seconds=False)
    new, stats = sample_events(tiny, long_prompt, end_prompt, 9990, top_p=1.0, max_notes=2, generator=torch.Generator().manual_seed(0))
    assert stats["n_notes"] <= 2
    _, stats2 = sample_events(tiny, long_prompt, end_prompt, 9990, time_budget_s=0.0)
    assert stats2["stop_reason"] == "time_budget" and stats2["n_events"] == 0
    _, stats3 = sample_events(tiny, long_prompt, end_prompt, 9990, should_stop=lambda: True)
    assert stats3["stop_reason"] == "cancelled"


def test_backend_continue_notes_absolute_times_and_streaming(tiny):
    backend = AnticipationBackend(tiny, history_s=20.0)
    history = [n.shifted(100.0) for n in random_notes(40, seed=8, step=0.25)]  # beyond MAX_TIME: must be relativized
    start, end = 110.0, 185.0
    streamed = []
    out = []
    for seed in range(5):
        out = backend.continue_notes(history, start, end, top_p=1.0, pitch_range=(50, 60), on_note=streamed.append, seed=seed)
        if out:
            break
    assert out, "random model should produce at least one note in five tries"
    assert streamed[-len(out):] == out
    assert all(start <= n.onset_s < end and 50 <= n.pitch <= 60 for n in out)
    assert backend.last_stats["window_start_s"] == 90.0
    with pytest.raises(ValueError):
        backend.continue_notes(history, 110.0, 200.0)  # 20 s history + 90 s > 100 s


def test_dummy_backend():
    b = DummyBackend(bpm=120, density=1.0)
    notes = b.continue_notes([Note(0, 0.1, 60)], 1.0, 3.0, pitch_range=(55, 65), seed=0)
    assert len(notes) == 8 and all(55 <= n.pitch <= 65 for n in notes)
    assert len(b.continue_notes([], 0, 10, max_notes=3, seed=0)) == 3
