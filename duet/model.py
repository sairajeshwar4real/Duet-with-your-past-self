"""Model loading and the constrained, KV-cached sampler used at jam time.

The core is :func:`sample_events`, which follows ``anticipation.sample.add_token``
(three tokens per event, ``safe_logits`` + ``future_logits`` + ``nucleus``) with extra
masks: only the requested instrument and only pitches in ``pitch_range``.

KV caching: ``add_token`` re-relativizes the history each step, but the offset only
changes when the context window slides. We keep the offset fixed and reuse the cache
until the context is full, then trim the oldest events (to ``trim_to_tokens``),
re-relativize and rebuild the cache. One forward pass per token instead of a full
re-encode per token.

Backends share one interface (:class:`Backend.continue_notes`) so the jam engine and the
evaluation can swap between the Anticipatory Music Transformer, the REMI fallback
(``duet/remi.py``) and a dummy random-walk backend for hardware-free development.

CLI (quick listening test)::

    python -m duet.model --midi take.mid --start 20 --end 30 --model base --out cont.mid
    python -m duet.model --midi take.mid --start 20 --end 30 --model personal --participant P01 --profile
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Optional, Sequence

import torch
import torch.nn.functional as F
from anticipation import ops
from anticipation.config import CONTEXT_SIZE, MAX_PITCH, MAX_TIME, TIME_RESOLUTION
from anticipation.sample import future_logits, nucleus, safe_logits
from anticipation.vocab import AUTOREGRESS, DUR_OFFSET, NOTE_OFFSET, REST, TIME_OFFSET, VOCAB_SIZE

from duet.config import Config, load_config, setup_logging
from duet.finetune import META_FILE, pick_device
from duet.tokens import Note, events_to_notes, notes_to_events, read_midi_notes, relativize, write_midi

log = logging.getLogger(__name__)

NoteCallback = Callable[[Note], None]
StopCheck = Callable[[], bool]


# --------------------------------------------------------------------------- masks


def note_mask(instrument: int = 0, pitch_range: Optional[Sequence[int]] = None, allow_rest: bool = True) -> torch.Tensor:
    """Boolean vocab mask that is True for allowed *note* tokens."""
    lo, hi = (0, MAX_PITCH - 1) if pitch_range is None else (int(pitch_range[0]), int(pitch_range[1]))
    mask = torch.zeros(VOCAB_SIZE, dtype=torch.bool)
    base = NOTE_OFFSET + instrument * MAX_PITCH
    mask[base + lo : base + hi + 1] = True
    if allow_rest:
        mask[REST] = True
    return mask


# --------------------------------------------------------------------------- core sampler


class _Stepper:
    """Feeds tokens to a causal LM with an optional KV cache; returns next-token logits on CPU."""

    def __init__(self, model, use_cache: bool = True) -> None:
        self.model = model
        self.device = next(model.parameters()).device
        self.use_cache = use_cache
        self.past = None
        self.full: list[int] = []
        self.n_forward = 0

    def reset(self, tokens: list[int]) -> torch.Tensor:
        self.past = None
        self.full = []
        return self.feed(tokens)

    def feed(self, tokens: list[int]) -> torch.Tensor:
        self.full.extend(tokens)
        if self.use_cache:
            ids = torch.tensor([tokens], device=self.device)
            out = self.model(input_ids=ids, past_key_values=self.past, use_cache=True)
            self.past = out.past_key_values
        else:
            ids = torch.tensor([self.full], device=self.device)
            out = self.model(input_ids=ids, use_cache=False)
        self.n_forward += 1
        return out.logits[0, -1].float().cpu()


@torch.no_grad()
def sample_events(
    model,
    prompt: list[int],
    start_tick: int,
    end_tick: int,
    top_p: float = 0.95,
    instrument: int = 0,
    pitch_range: Optional[Sequence[int]] = None,
    max_notes: Optional[int] = None,
    time_budget_s: Optional[float] = None,
    should_stop: Optional[StopCheck] = None,
    on_event: Optional[Callable[[list[int]], None]] = None,
    generator: Optional[torch.Generator] = None,
    trim_to_tokens: int = 768,
    use_cache: bool = True,
) -> tuple[list[int], dict]:
    """Sample events in ``[start_tick, end_tick)`` after ``prompt`` (padded event list).

    ``prompt`` times are absolute ticks of the caller's window (must be < ``MAX_TIME``).
    Returns ``(new_events, stats)``; new events are in the same time frame, REST included.
    """
    if end_tick >= MAX_TIME:
        raise ValueError(f"end_tick {end_tick} must be < MAX_TIME {MAX_TIME}; shorten history/continuation")
    t_start = time.perf_counter()
    z = [AUTOREGRESS]
    allowed_notes = note_mask(instrument, pitch_range)
    max_ctx_events = (CONTEXT_SIZE - len(z)) // 3 - 1  # leave room for the event being sampled
    trim_events = max(1, min(trim_to_tokens // 3, max_ctx_events))

    tokens = list(prompt)
    if len(tokens) // 3 > max_ctx_events:
        tokens = tokens[-3 * trim_events :]
    offset = ops.min_time(tokens, seconds=False)
    stepper = _Stepper(model, use_cache)
    logits = stepper.reset(z + ops.translate(tokens, -offset))
    cur_time = start_tick
    new_events: list[int] = []
    n_notes = 0
    stop_reason = "end_time"
    n_rebuilds = 0
    first_event_latency: Optional[float] = None

    while True:
        if time_budget_s is not None and time.perf_counter() - t_start > time_budget_s:
            stop_reason = "time_budget"
            break
        if should_stop is not None and should_stop():
            stop_reason = "cancelled"
            break
        new: list[int] = []
        for i in range(3):
            idx = len(z) + len(tokens) + len(new) - 1
            lg = safe_logits(logits.clone(), idx)
            if i == 0:
                lg = future_logits(lg, cur_time - offset)
            elif i == 2:
                lg[~allowed_notes] = -float("inf")
            lg = nucleus(lg, top_p)
            probs = F.softmax(lg, dim=-1)
            tok = int(torch.multinomial(probs, 1, generator=generator))
            new.append(tok)
            if i < 2:
                logits = stepper.feed([tok])
        new[0] += offset
        t = new[0] - TIME_OFFSET
        if t >= end_tick:
            break
        tokens.extend(new)
        new_events.extend(new)
        cur_time = t
        if first_event_latency is None:
            first_event_latency = time.perf_counter() - t_start
        if new[2] != REST:
            n_notes += 1
            if on_event is not None:
                on_event(new)
        if max_notes is not None and n_notes >= max_notes:
            stop_reason = "max_notes"
            break
        if len(tokens) // 3 > max_ctx_events:
            tokens = tokens[-3 * trim_events :]
            offset = ops.min_time(tokens, seconds=False)
            logits = stepper.reset(z + ops.translate(tokens, -offset))
            n_rebuilds += 1
        else:
            logits = stepper.feed([new[2]])  # time and duration were already fed above
    elapsed = time.perf_counter() - t_start
    stats = {
        "elapsed_s": elapsed,
        "n_notes": n_notes,
        "n_events": len(new_events) // 3,
        "n_forward": stepper.n_forward,
        "ms_per_forward": 1000 * elapsed / max(stepper.n_forward, 1),
        "stop_reason": stop_reason,
        "context_rebuilds": n_rebuilds,
        "first_event_latency_s": first_event_latency,
    }
    return new_events, stats


# --------------------------------------------------------------------------- backends


class Backend(ABC):
    """Common interface for every music model used by the jam engine and the evaluation."""

    name: str = "backend"

    def __init__(self) -> None:
        self.last_stats: dict = {}

    @abstractmethod
    def continue_notes(
        self,
        history_notes: Sequence[Note],
        start_s: float,
        end_s: float,
        top_p: Optional[float] = None,
        instrument: int = 0,
        pitch_range: Optional[Sequence[int]] = None,
        max_notes: Optional[int] = None,
        time_budget_s: Optional[float] = None,
        on_note: Optional[NoteCallback] = None,
        should_stop: Optional[StopCheck] = None,
        seed: Optional[int] = None,
        velocity: Optional[int] = None,
    ) -> list[Note]:
        """Generate notes with onsets in ``[start_s, end_s)`` continuing ``history_notes``.

        All times are absolute seconds on the caller's timeline. ``on_note`` is called for
        each note as soon as it is sampled (streaming), ``should_stop`` is polled between
        notes. Returns the generated notes; ``self.last_stats`` holds timing info.
        """


def _history_velocity(notes: Sequence[Note], default: int = 80) -> int:
    recent = [n.velocity for n in notes[-16:]]
    return int(round(sum(recent) / len(recent))) if recent else default


class AnticipationBackend(Backend):
    """Anticipatory Music Transformer (base or fine-tuned) with the constrained sampler."""

    name = "anticipation"

    def __init__(self, model, history_s: float = 20.0, top_p: float = 0.95, trim_to_tokens: int = 768, use_cache: bool = True) -> None:
        super().__init__()
        self.model = model
        self.history_s = history_s
        self.top_p = top_p
        self.trim_to_tokens = trim_to_tokens
        self.use_cache = use_cache

    def continue_notes(self, history_notes, start_s, end_s, top_p=None, instrument=0, pitch_range=None, max_notes=None,
                       time_budget_s=None, on_note=None, should_stop=None, seed=None, velocity=None) -> list[Note]:
        if end_s <= start_s:
            return []
        window_start = max(0.0, start_s - self.history_s)
        hist = sorted((n for n in history_notes if window_start <= n.onset_s < start_s), key=lambda n: (n.onset_s, n.pitch))
        vel = velocity if velocity is not None else _history_velocity(hist)
        start_tick = int(round((start_s - window_start) * TIME_RESOLUTION))
        end_tick = int(round((end_s - window_start) * TIME_RESOLUTION))
        if end_tick >= MAX_TIME:
            raise ValueError(f"history_s + continuation ({end_s - window_start:.1f} s) must stay under {MAX_TIME // TIME_RESOLUTION} s")
        events = notes_to_events(relativize(hist, window_start))  # history is always piano (instrument 0)
        prompt = ops.pad(events, start_tick)
        generator = torch.Generator().manual_seed(seed) if seed is not None else None

        def emit(ev: list[int]) -> None:
            if on_note is not None:
                for n in events_to_notes(ev, velocity=vel):
                    on_note(n.shifted(window_start))

        new, stats = sample_events(
            self.model, prompt, start_tick, end_tick, top_p if top_p is not None else self.top_p, instrument, pitch_range,
            max_notes, time_budget_s, should_stop, emit, generator, self.trim_to_tokens, self.use_cache,
        )
        stats.update({"prompt_events": len(prompt) // 3, "window_start_s": window_start})
        self.last_stats = stats
        return [n.shifted(window_start) for n in events_to_notes(new, velocity=vel, instrument=instrument)]


class DummyBackend(Backend):
    """Random-walk notes on an 8th-note grid; no model needed (for development and tests)."""

    name = "dummy"

    def __init__(self, bpm: float = 90.0, density: float = 0.7, latency_s: float = 0.0) -> None:
        super().__init__()
        self.bpm = bpm
        self.density = density
        self.latency_s = latency_s

    def continue_notes(self, history_notes, start_s, end_s, top_p=None, instrument=0, pitch_range=None, max_notes=None,
                       time_budget_s=None, on_note=None, should_stop=None, seed=None, velocity=None) -> list[Note]:
        t0 = time.perf_counter()
        rng = random.Random(seed)
        lo, hi = pitch_range if pitch_range is not None else (21, 108)
        pitch = history_notes[-1].pitch if history_notes else (lo + hi) // 2
        vel = velocity if velocity is not None else _history_velocity(list(history_notes))
        step = 60.0 / self.bpm / 2
        t = start_s
        out: list[Note] = []
        reason = "end_time"
        while t < end_s:
            if self.latency_s:
                time.sleep(self.latency_s)
            if time_budget_s is not None and time.perf_counter() - t0 > time_budget_s:
                reason = "time_budget"
                break
            if should_stop is not None and should_stop():
                reason = "cancelled"
                break
            if rng.random() < self.density:
                pitch = min(max(pitch + rng.choice([-4, -3, -2, -1, 1, 2, 3, 4]), lo), hi)
                n = Note(t, step * 0.9, pitch, vel)
                out.append(n)
                if on_note:
                    on_note(n)
                if max_notes is not None and len(out) >= max_notes:
                    reason = "max_notes"
                    break
            t += step
        self.last_stats = {"elapsed_s": time.perf_counter() - t0, "n_notes": len(out), "stop_reason": reason, "first_event_latency_s": 0.0}
        return out


# --------------------------------------------------------------------------- loading


def resolve_model_spec(spec: str, cfg: Config, participant: Optional[str] = None) -> str:
    """Map ``personal | base | other:P03 | dummy | <path or HF name>`` to a path / name."""
    if spec == "personal":
        if not participant:
            raise ValueError("--model personal needs --participant")
        return str(cfg.path("models_dir") / participant)
    if spec == "base":
        return cfg.model.base_model if cfg.model.backend != "remi" else str(cfg.resolve(cfg.model.remi.model_path))
    if spec.startswith("other:"):
        return str(cfg.path("models_dir") / spec.split(":", 1)[1])
    return spec


def load_lm(path_or_name: str, device: str = "cpu"):
    """Load a causal LM; a LoRA adapter directory is merged into its base model."""
    from transformers import AutoModelForCausalLM

    p = Path(path_or_name)
    if (p / "adapter_config.json").exists():
        from peft import PeftModel

        base_name = json.loads((p / "adapter_config.json").read_text())["base_model_name_or_path"]
        model = AutoModelForCausalLM.from_pretrained(base_name)
        model = PeftModel.from_pretrained(model, str(p)).merge_and_unload()
        log.info("Loaded LoRA adapter %s on %s", p, base_name)
    else:
        model = AutoModelForCausalLM.from_pretrained(str(path_or_name))
        log.info("Loaded model %s", path_or_name)
    return model.to(device).eval()


def load_backend(spec: str, cfg: Config, participant: Optional[str] = None, device: Optional[str] = None) -> Backend:
    """Build the backend for a model spec (see :func:`resolve_model_spec`)."""
    if spec == "dummy" or cfg.model.backend == "dummy":
        return DummyBackend(cfg.tempo.bpm)
    target = resolve_model_spec(spec, cfg, participant)
    meta_path = Path(target) / META_FILE
    backend = json.loads(meta_path.read_text()).get("backend", cfg.model.backend) if meta_path.exists() else cfg.model.backend
    device = pick_device(device or cfg.model.device)
    if backend == "remi":
        from duet.remi import RemiBackend

        return RemiBackend.from_pretrained(target, device=device, bpm=cfg.tempo.bpm, beats_per_bar=cfg.tempo.beats_per_bar, history_s=cfg.model.history_s)
    model = load_lm(target, device)
    return AnticipationBackend(model, cfg.model.history_s, cfg.model.top_p, cfg.model.trim_to_tokens)


# --------------------------------------------------------------------------- CLI


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Generate a continuation of a MIDI file (listening test / profiling).")
    parser.add_argument("--midi", required=True, help="input MIDI file (all notes are the prompt)")
    parser.add_argument("--start", type=float, required=True, help="continuation start (s); notes before are the prompt")
    parser.add_argument("--end", type=float, required=True, help="continuation end (s)")
    parser.add_argument("--model", default="base", help="personal | base | other:P03 | dummy | path")
    parser.add_argument("--participant", default=None)
    parser.add_argument("--out", default=None, help="output MIDI (tracks: prompt, continuation)")
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--pitch-min", type=int, default=None)
    parser.add_argument("--pitch-max", type=int, default=None)
    parser.add_argument("--max-notes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None, choices=["auto", "mps", "cpu"])
    parser.add_argument("--profile", action="store_true", help="also time anticipation.sample.generate (no KV cache) on the same prompt")
    parser.add_argument("--config", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    cfg = load_config(args.config)

    notes = read_midi_notes(args.midi)
    history = [n for n in notes if n.onset_s < args.start]
    backend = load_backend(args.model, cfg, args.participant, args.device)
    pitch_range = (args.pitch_min if args.pitch_min is not None else 0, args.pitch_max if args.pitch_max is not None else 127)
    gen = backend.continue_notes(history, args.start, args.end, top_p=args.top_p, pitch_range=pitch_range, max_notes=args.max_notes, seed=args.seed)
    st = backend.last_stats
    log.info("Generated %d notes in %.2f s (%s)", len(gen), st.get("elapsed_s", 0), json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items()}))

    if args.profile and isinstance(backend, AnticipationBackend):
        from anticipation.sample import generate

        window_start = st["window_start_s"]
        rel_hist = notes_to_events(relativize([n for n in history if n.onset_s >= window_start], window_start))
        t0 = time.perf_counter()
        ref = generate(backend.model, args.start - window_start, args.end - window_start, inputs=rel_hist, top_p=args.top_p or cfg.model.top_p)
        dt = time.perf_counter() - t0
        n_ref = len(events_to_notes(ops.clip(ref, args.start - window_start, args.end - window_start, clip_duration=False))) if ref else 0
        log.info("anticipation.sample.generate (no cache): %d notes in %.2f s; cached sampler: %d notes in %.2f s",
                 n_ref, dt, len(gen), st["elapsed_s"])

    if args.out:
        write_midi({"prompt": history, "continuation": gen}, args.out, bpm=cfg.tempo.bpm)
        log.info("Wrote %s", args.out)


if __name__ == "__main__":
    main()
