"""Beat grid, precise sleeping, and a MIDI metronome (channel 10) with count-in.

All timing in the project uses ``time.perf_counter()`` seconds. A :class:`Grid` maps
between wall-clock time and beats: beat 0 is at ``t0``. The metronome's count-in is
placed *before* ``t0`` so that recorded/jam time 0 is the first downbeat.
"""
from __future__ import annotations

import argparse
import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import mido

log = logging.getLogger(__name__)

Clock = Callable[[], float]


def sleep_until(target: float, clock: Clock = time.perf_counter, spin_s: float = 0.002, stop: Optional[threading.Event] = None) -> bool:
    """Sleep until ``clock() >= target``; coarse sleep, then busy-wait the last ``spin_s``.

    Returns ``False`` if ``stop`` was set while waiting.
    """
    while True:
        remaining = target - clock()
        if remaining <= 0:
            return True
        if stop is not None and stop.is_set():
            return False
        if remaining > spin_s:
            if stop is not None:
                stop.wait(min(remaining - spin_s, 0.05))
            else:
                time.sleep(min(remaining - spin_s, 0.05))
        # else: spin


@dataclass
class Grid:
    """Fixed-tempo beat grid; times are seconds relative to the session clock origin."""

    bpm: float
    beats_per_bar: int = 4
    origin_s: float = 0.0  # time of beat 0 (session-relative seconds)

    @property
    def beat_s(self) -> float:
        return 60.0 / self.bpm

    @property
    def bar_s(self) -> float:
        return self.beat_s * self.beats_per_bar

    def beat_at(self, t: float) -> float:
        """Fractional beat index at time ``t``."""
        return (t - self.origin_s) / self.beat_s

    def time_of_beat(self, beat: float) -> float:
        return self.origin_s + beat * self.beat_s

    def next_beat(self, t: float, every: float = 1.0) -> float:
        """Time of the first beat (multiple of ``every`` beats) at or after ``t``."""
        b = math.ceil(self.beat_at(t) / every - 1e-9) * every
        return self.time_of_beat(b)

    def quantize(self, t: float, subdivision: int = 4) -> float:
        """Round ``t`` to the nearest 1/``subdivision`` beat."""
        step = self.beat_s / subdivision
        return self.origin_s + round((t - self.origin_s) / step) * step


class Metronome:
    """Sends click notes on a MIDI channel in a background thread.

    ``start(t0)`` schedules the count-in so that beat 0 lands on ``t0`` (perf_counter time).
    """

    def __init__(
        self,
        port,
        bpm: float,
        beats_per_bar: int = 4,
        channel: int = 9,
        count_in_bars: int = 1,
        accent_note: int = 76,
        normal_note: int = 77,
        accent_velocity: int = 100,
        normal_velocity: int = 70,
        note_length_s: float = 0.05,
        clock: Clock = time.perf_counter,
        play_after_count_in: bool = True,
    ) -> None:
        self.port = port
        self.bpm = bpm
        self.beats_per_bar = beats_per_bar
        self.channel = channel
        self.count_in_bars = count_in_bars
        self.accent_note, self.normal_note = accent_note, normal_note
        self.accent_velocity, self.normal_velocity = accent_velocity, normal_velocity
        self.note_length_s = note_length_s
        self.clock = clock
        self.play_after_count_in = play_after_count_in
        self.muted = False
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.t0: Optional[float] = None

    @property
    def beat_s(self) -> float:
        return 60.0 / self.bpm

    @property
    def count_in_s(self) -> float:
        return self.count_in_bars * self.beats_per_bar * self.beat_s

    def start(self, t0: Optional[float] = None) -> float:
        """Start clicking; returns ``t0`` (time of beat 0, after the count-in)."""
        self.t0 = t0 if t0 is not None else self.clock() + self.count_in_s + 0.2
        self._thread = threading.Thread(target=self._run, name="metronome", daemon=True)
        self._thread.start()
        return self.t0

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _click(self, beat: int) -> None:
        accent = beat % self.beats_per_bar == 0
        note = self.accent_note if accent else self.normal_note
        vel = self.accent_velocity if accent else self.normal_velocity
        self.port.send(mido.Message("note_on", channel=self.channel, note=note, velocity=vel))
        sleep_until(self.clock() + self.note_length_s, self.clock, stop=self._stop)
        self.port.send(mido.Message("note_off", channel=self.channel, note=note, velocity=0))

    def _run(self) -> None:
        assert self.t0 is not None
        beat = -self.count_in_bars * self.beats_per_bar
        while not self._stop.is_set():
            if beat >= 0 and not self.play_after_count_in:
                break
            target = self.t0 + beat * self.beat_s
            if not sleep_until(target, self.clock, stop=self._stop):
                break
            if not self.muted:
                self._click(beat)
            beat += 1


def main(argv: Optional[list[str]] = None) -> None:
    from duet.config import load_config, setup_logging
    from duet.midi_io import channel_index, open_output

    parser = argparse.ArgumentParser(description="Play the metronome on a MIDI output port.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--bpm", type=float, default=None)
    parser.add_argument("--out", default=None, help="output port (default: virtual port from config)")
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    port = open_output(args.out or cfg.midi.output_port, cfg.midi.virtual_output_name)
    c = cfg.click
    m = Metronome(port, args.bpm or cfg.tempo.bpm, cfg.tempo.beats_per_bar, channel_index(cfg.midi.click_channel),
                  c.count_in_bars, c.accent_note, c.normal_note, c.accent_velocity, c.normal_velocity, c.note_length_s)
    t0 = m.start()
    try:
        sleep_until(t0 + args.seconds)
    except KeyboardInterrupt:
        pass
    m.stop()
    port.close()


if __name__ == "__main__":
    main()
