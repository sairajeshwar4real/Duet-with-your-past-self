"""Real-time jam engine: call-and-response or simultaneous accompaniment.

Examples::

    python -m duet.jam --participant P01 --mode callresponse --model personal --click
    python -m duet.jam --participant P01 --mode simultaneous --model base --partner-label "Partner B"
    python -m duet.jam --participant P01 --fake-midi data/raw/P01/2026-10-14_1530_blues.mid --dry-run --model dummy

Threads:

* MIDI input (rtmidi callback) or :class:`FakePlayer` (``--fake-midi``) -> :meth:`JamEngine.on_midi`
* generator (:meth:`JamEngine.run_callresponse` / :meth:`JamEngine.run_simultaneous`)
* :class:`Scheduler`: sends AI note_on/off at precise times to the output port
* :class:`duet.click.Metronome` (optional), keyboard controls (q / + / - / space)

All times inside the engine are *session seconds*: ``clock() - origin`` where beat 0 is
at ``origin`` (after the count-in). Everything is logged to ``logs/*.jsonl`` and each jam
is saved as a two-track MIDI file (human, ai).
"""
from __future__ import annotations

import argparse
import datetime as dt
import heapq
import itertools
import json
import logging
import random
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Optional, Sequence

import mido

from duet.click import Grid, Metronome, sleep_until
from duet.config import Config, JamConfig, load_config, setup_logging
from duet.licks import choose_lick, load_licks, realize_lick
from duet.model import Backend
from duet.tokens import Note, read_midi_notes, sort_notes, write_midi

log = logging.getLogger(__name__)

Clock = Callable[[], float]


# --------------------------------------------------------------------------- logging


class JsonlLogger:
    """Thread-safe JSONL event log; every record gets the session time ``t``."""

    def __init__(self, path: Optional[Path], session_time: Callable[[], float]) -> None:
        self.path = path
        self.session_time = session_time
        self._lock = threading.Lock()
        self._f = open(path, "w") if path else None
        self.records: list[dict] = []

    def write(self, type_: str, **fields) -> None:
        rec = {"t": round(self.session_time(), 4), "type": type_, **fields}
        with self._lock:
            self.records.append(rec)
            if self._f:
                self._f.write(json.dumps(rec) + "\n")
                self._f.flush()

    def close(self) -> None:
        if self._f:
            self._f.close()


# --------------------------------------------------------------------------- shared note buffer


class NoteBuffer:
    """Human and AI notes on the session timeline (thread-safe)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.human: list[Note] = []
        self.active: dict[int, tuple[float, int]] = {}  # pitch -> (onset, velocity)
        self.ai: list[Note] = []
        self.human_count = 0
        self.last_human_on = -1e9
        self.last_human_off = -1e9
        self.last_human_pitch: Optional[int] = None

    def note_on(self, pitch: int, velocity: int, t: float) -> Optional[Note]:
        """Register a key press; returns a completed note if the key was already down."""
        with self._lock:
            done = None
            if pitch in self.active:  # repeated note_on without note_off
                on, vel = self.active.pop(pitch)
                done = Note(on, max(t - on, 0.01), pitch, vel)
                self.human.append(done)
            self.active[pitch] = (t, velocity)
            self.human_count += 1
            self.last_human_on = t
            self.last_human_pitch = pitch
            return done

    def note_off(self, pitch: int, t: float) -> Optional[Note]:
        with self._lock:
            if pitch not in self.active:
                return None
            on, vel = self.active.pop(pitch)
            n = Note(on, max(t - on, 0.01), pitch, vel)
            self.human.append(n)
            if not self.active:
                self.last_human_off = t
            return n

    def keys_down(self) -> int:
        with self._lock:
            return len(self.active)

    def add_ai(self, notes: Sequence[Note]) -> None:
        with self._lock:
            self.ai.extend(notes)

    def remove_ai_from(self, t: float) -> int:
        """Forget AI notes with onset >= t (they were cancelled before being played)."""
        with self._lock:
            before = len(self.ai)
            self.ai = [n for n in self.ai if n.onset_s < t]
            return before - len(self.ai)

    def snapshot(self, now: float, since: float = 0.0, include_ai: bool = True) -> list[Note]:
        """All notes with onset in ``[since, now)``; held keys get a provisional duration."""
        with self._lock:
            notes = [n for n in self.human if since <= n.onset_s < now]
            notes += [Note(on, max(now - on, 0.01), p, v) for p, (on, v) in self.active.items() if since <= on < now]
            if include_ai:
                notes += [n for n in self.ai if since <= n.onset_s < now]
        return sort_notes(notes)

    def recent_velocity(self, k: int = 16, default: int = 80) -> int:
        with self._lock:
            v = [n.velocity for n in self.human[-k:]]
        return int(round(sum(v) / len(v))) if v else default


# --------------------------------------------------------------------------- scheduler


@dataclass(order=True)
class _Ev:
    t: float  # session seconds
    seq: int
    kind: str = field(compare=False)  # "on" | "off"
    note_id: int = field(compare=False)
    pitch: int = field(compare=False)
    velocity: int = field(compare=False)
    tag: str = field(compare=False, default="")


class Scheduler:
    """Sends note_on/off messages at precise session times on its own thread."""

    def __init__(self, port, clock: Clock, origin: float, channel: int = 0, spin_s: float = 0.002) -> None:
        self.port = port
        self.clock = clock
        self.origin = origin
        self.channel = channel
        self.spin_s = spin_s
        self._heap: list[_Ev] = []
        self._cv = threading.Condition()
        self._seq = itertools.count()
        self._ids = itertools.count()
        self._stop = False
        self._sounding: dict[int, int] = {}  # pitch -> note_id
        self.performed: list[dict] = []  # {"id", "pitch", "velocity", "on", "off", "intended_on", "tag"}
        self._perf_by_id: dict[int, dict] = {}
        self._thread = threading.Thread(target=self._run, name="scheduler", daemon=True)

    def now(self) -> float:
        return self.clock() - self.origin

    def start(self) -> None:
        self._thread.start()

    def schedule(self, note: Note, tag: str = "") -> int:
        nid = next(self._ids)
        with self._cv:
            heapq.heappush(self._heap, _Ev(note.onset_s, next(self._seq), "on", nid, note.pitch, note.velocity, tag))
            heapq.heappush(self._heap, _Ev(note.onset_s + max(note.dur_s, 0.02), next(self._seq), "off", nid, note.pitch, 0, tag))
            self._cv.notify()
        return nid

    def cancel_from(self, t: float, tag: Optional[str] = None) -> int:
        """Cancel notes (optionally only ``tag``) whose onset is >= t and that haven't started."""
        with self._cv:
            dead = {e.note_id for e in self._heap if e.kind == "on" and e.t >= t and (tag is None or e.tag == tag)}
            if dead:
                self._heap = [e for e in self._heap if e.note_id not in dead]
                heapq.heapify(self._heap)
                self._cv.notify()
            return len(dead)

    def pending(self) -> int:
        with self._cv:
            return sum(1 for e in self._heap if e.kind == "on")

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        for pitch in list(self._sounding):
            self._send("note_off", pitch, 0)
        self._sounding.clear()

    def _send(self, kind: str, pitch: int, velocity: int) -> None:
        self.port.send(mido.Message(kind, channel=self.channel, note=pitch, velocity=velocity))

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._stop and (not self._heap or self._heap[0].t - self.now() > self.spin_s):
                    timeout = 0.05 if not self._heap else min(0.05, self._heap[0].t - self.now() - self.spin_s)
                    self._cv.wait(timeout=max(timeout, 0.0005))
                if self._stop:
                    return
                ev = self._heap[0]
            while self.now() < ev.t:  # spin the last ~2 ms outside the lock
                pass
            with self._cv:
                if not self._heap or self._heap[0] is not ev:
                    continue  # cancelled or preempted while spinning
                heapq.heappop(self._heap)
            self._fire(ev)

    def _fire(self, ev: _Ev) -> None:
        t = self.now()
        if ev.kind == "on":
            if ev.pitch in self._sounding:  # re-trigger: release the previous AI note first
                self._send("note_off", ev.pitch, 0)
                prev = self._perf_by_id.get(self._sounding[ev.pitch])
                if prev is not None and prev["off"] is None:
                    prev["off"] = t
            self._send("note_on", ev.pitch, ev.velocity)
            self._sounding[ev.pitch] = ev.note_id
            rec = {"id": ev.note_id, "pitch": ev.pitch, "velocity": ev.velocity, "on": t, "off": None, "intended_on": ev.t, "tag": ev.tag}
            self.performed.append(rec)
            self._perf_by_id[ev.note_id] = rec
        else:
            if self._sounding.get(ev.pitch) == ev.note_id:
                self._send("note_off", ev.pitch, 0)
                del self._sounding[ev.pitch]
            rec = self._perf_by_id.get(ev.note_id)
            if rec is not None and rec["off"] is None:
                rec["off"] = t

    def performed_notes(self) -> list[Note]:
        end = self.now()
        return [Note(r["on"], max((r["off"] if r["off"] is not None else end) - r["on"], 0.01), r["pitch"], r["velocity"]) for r in self.performed]


# --------------------------------------------------------------------------- engine


@dataclass
class JamState:
    paused: bool = False
    lick_prob: float = 0.1
    response_end: float = -1e9
    responded_to: int = 0
    cancel_generation: bool = False


class JamEngine:
    """Owns the buffer, scheduler, logger and generation policy for one jam."""

    def __init__(
        self,
        backend: Backend,
        jc: JamConfig,
        grid: Grid,
        scheduler: Scheduler,
        logger: JsonlLogger,
        mode: str = "callresponse",
        licks: Optional[list[dict]] = None,
        rng: Optional[random.Random] = None,
        echo_port=None,
        echo_channel: int = 1,
    ) -> None:
        if mode not in ("callresponse", "simultaneous"):
            raise ValueError(f"unknown mode {mode}")
        self.backend = backend
        self.jc = jc
        self.grid = grid
        self.sched = scheduler
        self.log = logger
        self.mode = mode
        self.licks = licks or []
        self.rng = rng or random.Random()
        self.echo_port = echo_port
        self.echo_channel = echo_channel
        self.buf = NoteBuffer()
        self.state = JamState(lick_prob=jc.lick_prob)
        self.stop_event = threading.Event()
        self._gen_ids = itertools.count()
        self.stats = {"generations": 0, "missed_deadlines": 0, "late_notes": 0, "injections": 0, "ai_notes": 0}

    def now(self) -> float:
        return self.sched.now()

    # ---------------------------------------------------------------- input

    def on_midi(self, msg: mido.Message) -> None:
        """Input callback (rtmidi thread or fake player)."""
        t = self.now()
        if self.echo_port is not None and msg.type in ("note_on", "note_off"):
            self.echo_port.send(msg.copy(channel=self.echo_channel))
        if msg.type == "note_on" and msg.velocity > 0:
            done = self.buf.note_on(msg.note, msg.velocity, t)
            if done:
                self.log.write("human_note", **done.to_dict())
            if self.mode == "callresponse" and self.jc.polite and t < self.state.response_end:
                self.state.cancel_generation = True
                n = self.sched.cancel_from(t, tag="response")
                self.buf.remove_ai_from(t)
                self.state.response_end = t
                self.log.write("polite_stop", cancelled=n)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            done = self.buf.note_off(msg.note, t)
            if done:
                self.log.write("human_note", **done.to_dict())

    # ---------------------------------------------------------------- controls

    def toggle_pause(self) -> None:
        self.state.paused = not self.state.paused
        if self.state.paused:
            t = self.now()
            n = self.sched.cancel_from(t)
            self.buf.remove_ai_from(t)
            self.state.cancel_generation = True
            self.state.response_end = t
            self.log.write("control", key="space", paused=True, cancelled=n)
        else:
            self.log.write("control", key="space", paused=False)
        log.info("AI %s", "paused" if self.state.paused else "resumed")

    def change_lick_prob(self, delta: float) -> None:
        self.state.lick_prob = min(1.0, max(0.0, round(self.state.lick_prob + delta, 3)))
        self.log.write("control", key="+" if delta > 0 else "-", lick_prob=self.state.lick_prob)
        log.info("lick_prob = %.2f", self.state.lick_prob)

    # ---------------------------------------------------------------- generation helpers

    def _schedule(self, notes: Sequence[Note], gen_id: int, source: str, tag: str) -> None:
        for n in notes:
            self.sched.schedule(n, tag=tag)
            self.log.write("ai_note", gen_id=gen_id, source=source, **n.to_dict())
        self.buf.add_ai(notes)
        self.stats["ai_notes"] += len(notes)

    def _maybe_lick(self, start_s: float, end_s: float, pitch_range: Optional[Sequence[int]], gen_id: int, velocity: int) -> list[Note]:
        """With probability lick_prob, realize a dropped lick at ``start_s``."""
        if not self.licks or self.rng.random() >= self.state.lick_prob:
            return []
        lick = choose_lick(self.licks, self.rng)
        anchor = self.buf.last_human_pitch or 60
        notes = realize_lick(lick, start_s, self.grid.beat_s, anchor, pitch_range, velocity) if lick else None
        if not notes:
            return []
        notes = [n for n in notes if n.onset_s < end_s]
        self.stats["injections"] += 1
        self.log.write("injection", gen_id=gen_id, motif=lick["motif"], drop_score=lick["drop_score"], anchor=anchor,
                       start_s=start_s, notes=[n.to_dict() for n in notes])
        return notes

    def _velocity(self) -> int:
        return self.jc.ai_velocity if self.jc.ai_velocity is not None else self.buf.recent_velocity()

    # ---------------------------------------------------------------- call-and-response

    def should_respond(self, now: float) -> bool:
        s = self.state
        return (
            not s.paused
            and self.buf.human_count > s.responded_to
            and self.buf.keys_down() == 0
            and now >= s.response_end
            and now - self.buf.last_human_off >= self.jc.gap_beats * self.grid.beat_s
        )

    def respond_once(self) -> None:
        """Generate and stream one answer phrase starting on the next beat."""
        jc = self.jc
        requested = self.now()
        self.state.responded_to = self.buf.human_count
        self.state.cancel_generation = False
        gen_id = next(self._gen_ids)
        start = self.grid.next_beat(requested + jc.latency_margin_s)
        end = start + jc.response_bars * self.grid.bar_s
        self.state.response_end = end
        vel = self._velocity()
        history = self.buf.snapshot(requested, since=max(0.0, start - jc.history_s))

        lick = self._maybe_lick(start, end, None, gen_id, vel)
        gen_start = start
        if lick:
            self._schedule(lick, gen_id, "lick", "response")
            history = sort_notes(history + lick)
            gen_start = max(n.onset_s for n in lick) + 0.01

        late = 0
        streamed: list[Note] = []

        def on_note(n: Note) -> None:
            nonlocal late
            if n.onset_s < self.now() + 0.005:
                late += 1
                return
            streamed.append(n)
            self._schedule([n], gen_id, "model", "response")

        stop = lambda: self.state.cancel_generation or self.stop_event.is_set()  # noqa: E731
        notes: list[Note] = []
        attempts = 0
        while gen_start < end and attempts <= jc.empty_retries and not stop():
            attempts += 1
            notes = self.backend.continue_notes(history, gen_start, end, top_p=jc.top_p, on_note=on_note, velocity=vel, should_stop=stop)
            if streamed:
                break
            gen_start = max(gen_start, self.grid.next_beat(self.now() + jc.latency_margin_s))  # empty answer: resample
        st = self.backend.last_stats
        self.stats["generations"] += 1
        self.stats["late_notes"] += late
        self.log.write("generation", gen_id=gen_id, mode=self.mode, requested_at=requested, start_s=start, end_s=end,
                       latency_s=st.get("elapsed_s"), first_note_latency_s=st.get("first_event_latency_s"),
                       n_notes=len(streamed), n_generated=len(notes), n_late=late, n_lick=len(lick), attempts=attempts,
                       stop_reason=st.get("stop_reason"), missed=False)

    def run_callresponse(self, poll_s: float = 0.01) -> None:
        while not self.stop_event.is_set():
            if self.should_respond(self.now()):
                try:
                    self.respond_once()
                except Exception:  # keep jamming even if one generation fails
                    log.exception("generation failed")
            self.stop_event.wait(poll_s)

    # ---------------------------------------------------------------- simultaneous

    def hop_once(self, now: Optional[float] = None) -> bool:
        """Generate ``[next_beat, next_beat + lookahead)``; returns False if the deadline was missed."""
        jc = self.jc
        requested = self.now() if now is None else now
        gen_id = next(self._gen_ids)
        start = self.grid.next_beat(requested + jc.latency_margin_s) + (jc.lead_beats - 1) * self.grid.beat_s
        end = start + jc.lookahead_beats * self.grid.beat_s
        deadline = start - jc.latency_margin_s
        vel = self._velocity()
        history = self.buf.snapshot(min(requested, start), since=max(0.0, start - jc.history_s))
        lick = self._maybe_lick(start, end, jc.pitch_range, gen_id, vel)
        gen_start = max((n.onset_s for n in lick), default=start - 0.01) + 0.01 if lick else start
        notes = self.backend.continue_notes(
            sort_notes(history + lick), gen_start, end, top_p=jc.top_p, pitch_range=jc.pitch_range, velocity=vel,
            time_budget_s=max(deadline - self.now(), 0.0), should_stop=self.stop_event.is_set,
        ) if gen_start < end else []
        st = self.backend.last_stats
        finished = self.now()
        missed = finished > deadline or st.get("stop_reason") == "time_budget"
        self.stats["generations"] += 1
        self.log.write("generation", gen_id=gen_id, mode=self.mode, requested_at=requested, start_s=start, end_s=end,
                       latency_s=st.get("elapsed_s", finished - requested), first_note_latency_s=st.get("first_event_latency_s"),
                       n_notes=0 if missed else len(notes) + len(lick), n_lick=len(lick), stop_reason=st.get("stop_reason"),
                       deadline=deadline, finished_at=finished, missed=missed)
        if missed:
            self.stats["missed_deadlines"] += 1
            self.log.write("missed_deadline", gen_id=gen_id, deadline=deadline, finished_at=finished)
            return False
        cancelled = self.sched.cancel_from(start, tag="comp")
        self.buf.remove_ai_from(start)
        if cancelled:
            self.log.write("ai_cancelled", gen_id=gen_id, after_t=start, n=cancelled)
        self._schedule(lick, gen_id, "lick", "comp")
        self._schedule(notes, gen_id, "model", "comp")
        return True

    def run_simultaneous(self) -> None:
        while not self.stop_event.is_set():
            hop_t = self.grid.next_beat(self.now() + 1e-3, every=self.jc.hop_beats)
            if not sleep_until(hop_t + self.sched.origin, self.sched.clock, stop=self.stop_event):
                break
            if self.state.paused:
                continue
            try:
                self.hop_once()
            except Exception:
                log.exception("generation failed")

    def run(self) -> None:
        if self.mode == "callresponse":
            self.run_callresponse()
        else:
            self.run_simultaneous()


# --------------------------------------------------------------------------- fake player & keyboard


class FakePlayer:
    """Replays a MIDI file as the "human" by calling ``engine.on_midi`` at the right times."""

    def __init__(self, engine: JamEngine, notes: Sequence[Note], speed: float = 1.0, offset_s: float = 0.0) -> None:
        self.engine = engine
        self.events: list[tuple[float, mido.Message]] = []
        for n in notes:
            self.events.append(((n.onset_s / speed) + offset_s, mido.Message("note_on", note=n.pitch, velocity=n.velocity)))
            self.events.append((((n.onset_s + n.dur_s) / speed) + offset_s - 1e-4, mido.Message("note_off", note=n.pitch, velocity=0)))
        self.events.sort(key=lambda e: (e[0], e[1].type == "note_on"))
        self.done = threading.Event()
        self._thread = threading.Thread(target=self._run, name="fake-player", daemon=True)

    @property
    def duration_s(self) -> float:
        return self.events[-1][0] if self.events else 0.0

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        sched = self.engine.sched
        for t, msg in self.events:
            if not sleep_until(t + sched.origin, sched.clock, stop=self.engine.stop_event):
                break
            self.engine.on_midi(msg)
        self.done.set()


class KeyboardControls:
    """q quit, + / - lick_prob, space pause; terminal in cbreak mode while running."""

    def __init__(self, engine: JamEngine) -> None:
        self.engine = engine
        self._thread = threading.Thread(target=self._run, name="keyboard", daemon=True)
        self._old = None

    def start(self) -> None:
        if not sys.stdin.isatty():
            log.info("stdin is not a TTY: keyboard controls disabled (Ctrl-C to stop)")
            return
        import termios
        import tty

        self._old = termios.tcgetattr(sys.stdin.fileno())
        tty.setcbreak(sys.stdin.fileno())
        self._thread.start()

    def restore(self) -> None:
        if self._old is not None:
            import termios

            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._old)
            self._old = None

    def _run(self) -> None:
        import select

        e = self.engine
        while not e.stop_event.is_set():
            r, _, _ = select.select([sys.stdin], [], [], 0.1)
            if not r:
                continue
            ch = sys.stdin.read(1)
            if ch in ("q", "Q"):
                e.log.write("control", key="q")
                e.stop_event.set()
            elif ch in ("+", "="):
                e.change_lick_prob(+e.jc.lick_prob_step)
            elif ch in ("-", "_"):
                e.change_lick_prob(-e.jc.lick_prob_step)
            elif ch == " ":
                e.toggle_pause()


# --------------------------------------------------------------------------- session wrapper


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in s).strip("-") or "x"


def save_jam_midi(engine: JamEngine, path: Path, bpm: float) -> None:
    human = engine.buf.snapshot(engine.now() + 1e6, include_ai=False)
    write_midi({"human": human, "ai": engine.sched.performed_notes()}, path, bpm=bpm)


def main(argv: Optional[list[str]] = None) -> None:
    from duet.midi_io import MockOutput, channel_index, open_input, open_output

    parser = argparse.ArgumentParser(description="Jam with your past self (q quit, +/- lick probability, space pause AI).")
    parser.add_argument("--participant", required=True)
    parser.add_argument("--mode", choices=["callresponse", "simultaneous"], default=None)
    parser.add_argument("--model", default=None, help="personal | base | other:P03 | dummy | path (logged as the condition)")
    parser.add_argument("--partner-label", default=None, help='what the screen shows, e.g. "Partner A"')
    parser.add_argument("--show-condition", action="store_true", help="print the model/condition (not blind)")
    parser.add_argument("--bpm", type=float, default=None)
    parser.add_argument("--in", dest="in_port", default=None, help="MIDI input port (substring ok)")
    parser.add_argument("--out", dest="out_port", default=None, help="MIDI output port (default: virtual 'Duet AI')")
    parser.add_argument("--click", action="store_true", help="metronome with count-in on channel 10")
    parser.add_argument("--fake-midi", default=None, help="replay this MIDI file as the human (no keyboard needed)")
    parser.add_argument("--speed", type=float, default=1.0, help="fake-midi playback speed")
    parser.add_argument("--dry-run", action="store_true", help="no MIDI output; send to a mock port")
    parser.add_argument("--seconds", type=float, default=None, help="stop after this many seconds")
    parser.add_argument("--lick-prob", type=float, default=None)
    parser.add_argument("--gap-beats", type=float, default=None)
    parser.add_argument("--response-bars", type=int, default=None)
    parser.add_argument("--no-polite", action="store_true")
    parser.add_argument("--pitch-range", type=int, nargs=2, default=None, metavar=("LO", "HI"))
    parser.add_argument("--device", default=None, choices=["auto", "mps", "cpu"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    cfg: Config = load_config(args.config)
    jc = cfg.jam
    for attr, val in (("mode", args.mode), ("model", args.model), ("partner_label", args.partner_label), ("lick_prob", args.lick_prob),
                      ("gap_beats", args.gap_beats), ("response_bars", args.response_bars), ("pitch_range", args.pitch_range)):
        if val is not None:
            setattr(jc, attr, list(val) if attr == "pitch_range" else val)
    if args.no_polite:
        jc.polite = False
    bpm = args.bpm or cfg.tempo.bpm
    cfg.tempo.bpm = bpm
    cfg.model.history_s = jc.history_s
    if not args.show_condition:  # blind: don't print which model is loaded
        for name in ("duet.model", "duet.remi", "transformers", "httpx", "httpx2", "huggingface_hub"):
            logging.getLogger(name).setLevel(logging.WARNING)

    from duet.model import load_backend

    backend = load_backend(jc.model, cfg, args.participant, args.device)
    t_warm = time.perf_counter()
    backend.continue_notes([Note(0.0, 0.3, 60, 80), Note(0.5, 0.3, 64, 80)], 1.0, 3.0, max_notes=4, seed=0)  # warm up (MPS kernels)
    log.info("Model ready (warm-up %.2f s)", time.perf_counter() - t_warm)
    licks = load_licks(cfg.path("licks_dir") / f"{args.participant}.json", jc.lick_min_score, jc.lick_top_k)
    if not licks and jc.lick_prob > 0:
        log.warning("No licks found for %s (run python -m duet.licks); injection disabled", args.participant)

    out_port = MockOutput() if args.dry_run else open_output(args.out_port or cfg.midi.output_port, cfg.midi.virtual_output_name)
    clock = time.perf_counter
    metronome = None
    if args.click or cfg.click.enabled:
        c = cfg.click
        metronome = Metronome(out_port, bpm, cfg.tempo.beats_per_bar, channel_index(cfg.midi.click_channel), c.count_in_bars,
                              c.accent_note, c.normal_note, c.accent_velocity, c.normal_velocity, c.note_length_s, clock)
        origin = clock() + metronome.count_in_s + 0.3
    else:
        origin = clock() + 0.3

    started = dt.datetime.now()
    stem = f"{args.participant}_{started:%Y%m%d-%H%M%S}_{jc.mode}_{_slug(jc.partner_label)}"
    logs_dir = cfg.path("logs_dir")
    logs_dir.mkdir(parents=True, exist_ok=True)
    jlog = JsonlLogger(logs_dir / f"{stem}.jsonl", lambda: clock() - origin)
    sched = Scheduler(out_port, clock, origin, channel_index(cfg.midi.ai_channel))
    grid = Grid(bpm, cfg.tempo.beats_per_bar, 0.0)
    engine = JamEngine(backend, jc, grid, sched, jlog, jc.mode, licks, random.Random(args.seed),
                       echo_port=out_port if (args.fake_midi and not args.dry_run) else None, echo_channel=channel_index(2))
    jlog.write("session_start", participant=args.participant, mode=jc.mode, condition=jc.model, partner_label=jc.partner_label,
               backend=backend.name, bpm=bpm, started_at=started.isoformat(timespec="seconds"), fake_midi=args.fake_midi,
               dry_run=args.dry_run, settings={k: getattr(jc, k) for k in jc.__dataclass_fields__}, n_licks=len(licks))

    in_port = None
    player = None
    if args.fake_midi:
        player = FakePlayer(engine, read_midi_notes(args.fake_midi), args.speed)
    else:
        in_port = open_input(args.in_port or cfg.midi.input_port, callback=engine.on_midi)

    keys = KeyboardControls(engine)
    gen_thread = threading.Thread(target=engine.run, name="generator", daemon=True)
    print(f"\n  Jamming with {jc.partner_label}  ({jc.mode}, {bpm:g} bpm)\n  q quit · +/- lick probability · space pause AI\n", flush=True)
    try:
        if metronome:
            metronome.start(origin)
        sched.start()
        gen_thread.start()
        if player:
            player.start()
        keys.start()
        while not engine.stop_event.is_set():
            if args.seconds and engine.now() >= args.seconds:
                break
            if player and player.done.is_set() and engine.now() > player.duration_s + 2 * grid.bar_s + 1.0:
                break
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop_event.set()
        keys.restore()
        gen_thread.join(timeout=5.0)
        sched.stop()
        if metronome:
            metronome.stop()
        if in_port is not None:
            in_port.close()
        jlog.write("session_end", duration_s=engine.now(), **engine.stats)
        jlog.close()
        save_jam_midi(engine, logs_dir / f"{stem}.mid", bpm)
        if not args.dry_run:
            out_port.close()
        log.info("Saved %s.{jsonl,mid} (%s)", logs_dir / stem, ", ".join(f"{k}={v}" for k, v in engine.stats.items()))


if __name__ == "__main__":
    main()
