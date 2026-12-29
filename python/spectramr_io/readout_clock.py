"""When every sample of a sequence is taken, by the clock of the scanner. What reaches the receiver from outside the
patient (``interference``) follows this clock and not the magnetisation, and so do the repeats of ``echo_error``."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io.sequence_read import read_periods

__all__ = ["Clock", "read_clock"]

#: Labels that count repeats of one line, in place of the times it is played.
_REPEATS = ("REP", "AVG")


@dataclass(frozen=True)
class Clock:
    """One row per readout in play order. ``t_s`` ``(sample,)`` holds all samples one after another, in seconds from the
    centre of the first pulse, and ``turns`` the phase in turns that the receiver of the file adds to what it reads: its
    phase and frequency offset. ``excitation`` counts the shots and ``repeat`` how often the same line was read before."""

    samples: np.ndarray
    dwell_s: np.ndarray
    excitation: np.ndarray
    repeat: np.ndarray
    t_s: np.ndarray
    turns: np.ndarray

    def of_sample(self, rows: np.ndarray) -> np.ndarray:
        """``rows``, one a readout, for every sample."""
        return np.repeat(rows, self.samples, axis=0)

    def samples_of(self, lines: Sequence[int]) -> np.ndarray:
        """Where the samples of the readouts ``lines`` are."""
        start = np.concatenate([[0], np.cumsum(self.samples)[:-1]])
        return np.concatenate([np.arange(start[i], start[i] + self.samples[i]) for i in lines])

    def only(self, lines: Sequence[int] | None) -> Clock:
        """The readouts ``lines`` alone, in that order."""
        if lines is None:
            return self
        pick, at = np.asarray(lines, dtype=np.int64), self.samples_of(lines)
        rows = {n: getattr(self, n)[pick] for n in ("samples", "dwell_s", "excitation", "repeat")}
        return replace(self, **rows, t_s=self.t_s[at], turns=self.turns[at])


def _repeats(seq: Any, readouts: list[dict]) -> np.ndarray:
    """How often each line was read before: at one place of k-space, one time after its excitation and one set of labels."""
    seen: dict[tuple, int] = {}
    out = []
    for event, readout in zip(seq.timeline(), readouts, strict=True):
        labels = event.labels
        if any(n in labels for n in _REPEATS):
            out.append(sum(labels.get(n, 0) * 100003**i for i, n in enumerate(_REPEATS)))
            continue
        ends = np.rint(event.k[[0, -1]] * 1e2).astype(np.int64).tobytes()
        after = round((float(event.sample_times_s[0]) - event.t_excitation_s) * 1e7)
        key = (ends, after, len(readout["t_s"]), tuple(sorted(labels.items())))
        out.append(seen.get(key, 0))
        seen[key] = out[-1] + 1
    return np.array(out, dtype=np.int64)


def read_clock(seq: Any, field_t: float, *, without_phases: bool = False) -> Clock:
    """The :class:`Clock` of ``seq``. ``without_phases`` is for a scan that leaves the phases of the pulses and the receiver
    out of its samples: ``turns`` then takes those of the pulses off too, so that both have one reference."""
    offsets = _native.sequence_adc_offsets(seq.native, float(field_t))
    roles, periods, readouts = read_periods(seq, field_t, full=any(offsets))
    centre = np.asarray(_native.sequence_pulse_events(seq.native)["center_s"])
    shot = np.cumsum([excites for excites, _ in roles]) - 1
    t_s, turns = [], []
    for readout, f in zip(readouts, offsets, strict=True):
        t, p = np.asarray(readout["t_s"]), readout["period"]
        # The receiver's phase counts from the start of the event, half a dwell time before its first sample.
        phase = f * (t - t[0] + 0.5 * readout["dwell_s"]) - readout["phase_rad"] / (2.0 * math.pi)
        if without_phases:
            excite = p - 1 if roles[p][1] else p
            signal = 2.0 * periods[p]["phase_rad"] + math.pi if roles[p][1] else 0.0
            back = -1.0 if roles[p][1] else 1.0
            signal += back * periods[excite]["phase_rad"] - readout["phase_rad"]
            phase = phase - signal / (2.0 * math.pi)
        t_s.append(t + centre[p] - centre[0])
        turns.append(phase)
    return Clock(
        samples=np.array([len(t) for t in t_s], dtype=np.int64),
        dwell_s=np.array([r["dwell_s"] for r in readouts]),
        excitation=shot[[r["period"] for r in readouts]],
        repeat=_repeats(seq, readouts),
        t_s=np.concatenate(t_s),
        turns=np.concatenate(turns),
    )
