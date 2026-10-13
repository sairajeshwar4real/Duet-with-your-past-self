"""MIDI port helpers: list ports, open input/output, create the virtual "Duet AI" port.

Run ``python -m duet.midi_io --list`` to see what macOS exposes (IAC Driver buses,
USB keyboards, GarageBand's virtual inputs, ...).
"""
from __future__ import annotations

import argparse
import logging
import threading
import time
from typing import Callable, Optional

import mido

log = logging.getLogger(__name__)

MessageCallback = Callable[[mido.Message], None]


def list_ports() -> dict[str, list[str]]:
    """Return available input and output port names."""
    return {"inputs": list(mido.get_input_names()), "outputs": list(mido.get_output_names())}


def _match_port(name: Optional[str], available: list[str], kind: str) -> str:
    """Exact match first, then case-insensitive substring match."""
    if not available:
        raise RuntimeError(f"No MIDI {kind} ports found. Is the keyboard connected / IAC Driver enabled?")
    if name is None:
        return available[0]
    if name in available:
        return name
    hits = [p for p in available if name.lower() in p.lower()]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise RuntimeError(f"MIDI {kind} port '{name}' not found. Available: {available}")
    raise RuntimeError(f"MIDI {kind} port '{name}' is ambiguous: {hits}")


def open_input(name: Optional[str] = None, callback: Optional[MessageCallback] = None) -> mido.ports.BaseInput:
    """Open an input port (``None`` = first available). ``callback`` runs on rtmidi's thread."""
    port_name = _match_port(name, mido.get_input_names(), "input")
    log.info("Opening MIDI input: %s", port_name)
    return mido.open_input(port_name, callback=callback)


def open_output(name: Optional[str] = None, virtual_name: str = "Duet AI") -> mido.ports.BaseOutput:
    """Open a named output port, or create a virtual one if ``name`` is ``None``.

    On macOS, a virtual port shows up as a MIDI source in GarageBand / Logic / any DAW.
    """
    if name is None:
        log.info("Creating virtual MIDI output port '%s'", virtual_name)
        return mido.open_output(virtual_name, virtual=True)
    port_name = _match_port(name, mido.get_output_names(), "output")
    log.info("Opening MIDI output: %s", port_name)
    return mido.open_output(port_name)


def channel_index(channel_1based: int) -> int:
    """Convert a 1-based MIDI channel (as musicians count) to mido's 0-based index."""
    if not 1 <= channel_1based <= 16:
        raise ValueError(f"MIDI channel must be 1..16, got {channel_1based}")
    return channel_1based - 1


class MockOutput:
    """Stand-in output port that records ``(perf_counter_time, message)`` pairs.

    Used by tests and by ``jam --dry-run`` so everything runs without hardware.
    """

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self.clock = clock
        self.sent: list[tuple[float, mido.Message]] = []
        self.closed = False
        self._lock = threading.Lock()
        self.name = "mock"

    def send(self, msg: mido.Message) -> None:
        with self._lock:
            self.sent.append((self.clock(), msg))

    def reset(self) -> None:
        """All-notes-off is a no-op for the mock."""

    def close(self) -> None:
        self.closed = True


def all_notes_off(port, channels: Optional[list[int]] = None) -> None:
    """Send CC123 (all notes off) on the given 0-based channels (default: all)."""
    for ch in channels if channels is not None else range(16):
        port.send(mido.Message("control_change", channel=ch, control=123, value=0))


def main(argv: Optional[list[str]] = None) -> None:
    from duet.config import setup_logging

    parser = argparse.ArgumentParser(description="MIDI port utilities.")
    parser.add_argument("--list", action="store_true", help="list MIDI input and output ports")
    parser.add_argument("--monitor", metavar="PORT", nargs="?", const="", help="print incoming messages from PORT (default: first input)")
    args = parser.parse_args(argv)
    setup_logging()

    if args.list or args.monitor is None:
        ports = list_ports()
        log.info("MIDI inputs (%d):", len(ports["inputs"]))
        for p in ports["inputs"]:
            log.info("  in : %s", p)
        log.info("MIDI outputs (%d):", len(ports["outputs"]))
        for p in ports["outputs"]:
            log.info("  out: %s", p)
    if args.monitor is not None:
        with open_input(args.monitor or None) as port:
            log.info("Monitoring %s, Ctrl-C to stop", port.name)
            try:
                for msg in port:
                    log.info("%s", msg)
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
