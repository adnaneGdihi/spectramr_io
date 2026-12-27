"""When a cine has its pulses, also before it and between its groups of lines: what blood that comes and goes
remembers (``cine_inflow``). A balanced sequence turns it from pulse to pulse, so half a pulse matters. SIMULATED."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np

from spectramr_io.heart_rhythm import Heartbeat, contraction

__all__ = ["Train", "beat", "earlier", "nearest", "pulses_of"]


class Train(NamedTuple):
    """The pulses of a history: contraction and height of the heart at each, and those that are asked for."""

    beat: Any
    lift: Any
    wanted: Any
    periodic: bool
    #: The pulse that is the scan's first.
    first: int = 0


def nearest(place: Any) -> Any:
    """The whole number next to each ``place``, the lower one of two alike."""
    return np.ceil(np.asarray(place) - 0.5 - 1e-6).astype(int)


def beat(
    clock: Heartbeat,
    tr_s: float,
    first_s: float,
    before: int,
    lift: float,
    at_s: Any,
    repeats: bool = True,
) -> tuple[Train, Any]:
    """The pulses of a regular beat, one of them ``first_s`` after its R wave, and which of those it keeps is nearest to each of
    the times ``at_s``. Where the beat is a whole number of pulses and the pulses repeat, it is one lap; else ``before`` pulses lead to it."""
    rr = clock.rr_ms * 1e-3
    count = round(rr / tr_s)
    lap = repeats and abs(rr / tr_s - count) < 1e-5
    at = nearest((np.mod(at_s, rr) - first_s) / tr_s)
    at = at % count if lap else at + before
    pulses = np.arange(count) if lap else np.arange(int(at.max()) + 1) - before
    kept, row = np.unique(at, return_inverse=True)
    level = contraction((first_s + pulses * tr_s) / rr, clock.filling)
    return Train(level, np.full(len(pulses), lift), kept, lap, 0 if lap else before), row


def pulses_of(times_s: Any, tr_s: float, before: int) -> tuple[Any, Any]:
    """When a scan that reads at ``times_s`` has its pulses, from ``before`` of them ahead of the first, and which of them each
    time is. They go on between two groups of a gated scan; the last wait before a group is one to two repetitions."""
    times, which = np.unique(np.round(np.asarray(times_s), 9), return_inverse=True)
    many = np.append(np.maximum(np.floor(np.diff(times) / tr_s + 1e-6).astype(int), 1), 1)
    first = np.cumsum(many) - many
    step = np.arange(many.sum()) - np.repeat(first, many)
    at = np.repeat(times, many) + step * tr_s
    return np.append(times[0] - np.arange(before, 0, -1) * tr_s, at), before + first[which]


def earlier(clock: Heartbeat, seconds: float) -> Heartbeat:
    """``clock`` with the regular beats before its list written out for ``seconds``."""
    if clock.regular:
        return clock
    more = math.ceil(seconds * 1e3 / clock.rr_ms) + 1
    return replace(
        clock, beats_ms=(clock.rr_ms,) * more + clock.beats_ms, before=clock.before + more,
        strengths=clock.strengths and (1.0,) * more + clock.strengths,
        kicks=clock.kicks and (True,) * more + clock.kicks,
    )  # fmt: skip
