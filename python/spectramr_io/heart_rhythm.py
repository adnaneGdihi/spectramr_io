"""The beats of a heart: when each begins, how long its systole lasts and how strongly it contracts.

:func:`heart_state` is the ONE map from the time of an excitation to the state of the heart; the renderer
reads its ``contraction`` and flowing blood its ``cycle`` and ``stroke``. A :class:`Heartbeat` without
``beats_ms`` beats regularly. SIMULATED data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from typing import Any

import numpy as np

from spectramr_io.heart_filling import ADULT, EJECTION, Filling

__all__ = [
    "END_SYSTOLE", "FILLED", "HeartState", "Heartbeat", "contraction", "end_systoles",
    "expected_stroke", "heart_state", "real_times", "true_waves",
]  # fmt: skip

#: Shares of the RR interval of a regular beat: end-systole, and the end of the backflow in the arteries after it.
#: How the ventricle fills is ``heart_filling``.
END_SYSTOLE, FILLED = 0.35, 0.60
#: The strongest contraction the renderer draws, over that of a regular beat; a beat that asks for more is
#: refused. Its stroke, an area ratio, is 1.34.
STRONGEST = 1.5
#: Change of the time to end-systole with heart rate, ms per beat/min: -1.6 in men, -1.8 in women (Meyer
#: 2017, doi:10.1371/journal.pone.0179011, table 2, real-time MRI, volunteers at rest pooled). A patient's
#: ``rr_ms`` is the resting rate, whose systole is END_SYSTOLE of it whatever the rate. That single beats
#: follow this slope around it, by the interval before them, is an ASSUMPTION.
SYSTOLE_SLOPE = -1.7
#: Change of the ejection of a beat with the logarithm of the interval before it and of the one before
#: that: slopes of the peak ejection velocity in atrial fibrillation with normal ventricles, over that velocity
#: at an interval of 1 s (Ko 2005, doi:10.3346/jkms.2005.20.1.20). ASSUMPTIONS: stroke volume follows alike,
#: the same share holds around another resting interval, the logarithm is natural (the paper does not say) and the
#: two effects add.
INTERVAL_FORCE = (0.33, -0.15)
#: Shortest RR interval that is accepted, ms, and the most of a beat that its systole may take.
SHORTEST_MS, LONGEST_SYSTOLE = 250.0, 0.8


@dataclass(frozen=True)
class Heartbeat:
    """A beat takes ``rr_ms``; the scan starts at the share ``start`` of one. With ``gate_ms`` the
    scan is gated: ``shots_per_beat`` excitations follow each R wave after that delay.

    ``beats_ms`` are successive RR intervals of an irregular rhythm; ``rr_ms`` then is its regular beat,
    whose systole, filling and stroke are the measure of the others. The first ``before`` of them are
    over when the scan starts in the next; before the list every beat was regular. ``strengths``, one per
    beat, multiply its stroke volume (an ectopic beat ejects less than its filling allows). A scan
    longer than the list is refused. ``kicks``, one per beat, say whether the atrium contracts at its end; empty:
    always. ``filling`` is how the ventricle fills.

    ``triggers_s``, seconds after the start of the scan and none before it, are the R waves the scanner detects;
    None is every true one from the start on.

    A regular gated heart does not play the wait for the next R wave, and breathing goes on by played
    time. With ``beats_ms`` or ``triggers_s`` the waits count: :func:`real_times` is the clock."""

    rr_ms: float
    start: float = 0.0
    gate_ms: float | None = None
    shots_per_beat: int = 1
    beats_ms: tuple[float, ...] = ()
    before: int = 0
    strengths: tuple[float, ...] = ()
    triggers_s: tuple[float, ...] | None = None
    kicks: tuple[bool, ...] = ()
    filling: Filling = ADULT

    def __post_init__(self) -> None:
        if not (self.rr_ms > 0 and 0 <= self.start <= 1 and self.shots_per_beat >= 1):
            raise ValueError(f"heartbeat needs rr_ms > 0, start in [0, 1] and shots, got {self}")
        if self.gate_ms is not None and not 0 <= self.gate_ms < self.rr_ms:
            raise ValueError(
                f"gate_ms must lie within the beat of {self.rr_ms} ms, got {self.gate_ms}"
            )
        for name in ("beats_ms", "strengths", "triggers_s"):
            if (given := getattr(self, name)) is not None:
                object.__setattr__(self, name, tuple(float(v) for v in given))
        beats, waves = self.beats_ms, self.triggers_s
        if not all(math.isfinite(v) and v >= SHORTEST_MS for v in beats):
            raise ValueError(
                f"beats_ms: an RR interval lasts at least {SHORTEST_MS} ms, got {beats}"
            )
        if not 0 <= self.before <= max(len(beats) - 1, 0):
            raise ValueError(
                f"before must leave a beat of {len(beats)} for the scan, got {self.before}"
            )
        if self.strengths and len(self.strengths) != len(beats):
            raise ValueError(f"strengths: {len(self.strengths)} values for {len(beats)} beats")
        if self.kicks and len(self.kicks) != len(beats):
            raise ValueError(f"kicks: {len(self.kicks)} values for {len(beats)} beats")
        if not all(0 <= v <= 2 for v in self.strengths):
            raise ValueError(f"strengths must lie in [0, 2], got {self.strengths}")
        if waves is not None and not (
            all(map(math.isfinite, waves)) and all(b > a for a, b in pairwise(waves))
        ):
            raise ValueError(f"triggers_s must rise, got {waves}")
        if waves and waves[0] < 0:
            raise ValueError(f"triggers_s start with the scan, at 0 or later, got {waves[0]}")
        if beats:
            _beats(self)  # refuses a beat that cannot be drawn

    @property
    def regular(self) -> bool:
        return not self.beats_ms


@dataclass(frozen=True, eq=False)
class HeartState:
    """The heart at each of the times asked for. ``cycle`` counts beats plus the share of a REGULAR beat:
    ``cycle % 1`` is 0 at an R wave and :data:`END_SYSTOLE` at every end-systole, however long the beat.
    ``contraction`` is 0 at a regular end-diastole and 1 at a regular end-systole. ``beat`` counts the
    beats since the start of the scan. ``stroke`` is an area ratio of one slice, not of volumes: what the
    cavity loses there between the start of the beat and its end-systole, over a regular beat."""

    cycle: Any
    contraction: Any
    beat: Any
    stroke: Any


def contraction(share: Any, filling: Filling = ADULT) -> Any:
    """How contracted the ventricle is at the shares ``share`` of the RR interval: a cosine to 1 at
    end-systole, then down as ``filling`` says, to 0 at the next R wave."""
    s = np.asarray(share, dtype=np.float64) % 1.0
    rise = 0.5 * (1 - np.cos(math.pi * s / END_SYSTOLE))
    fall = filling.contraction(np.maximum(s - END_SYSTOLE, 0.0), 1.0 - END_SYSTOLE, 1.0)
    return np.where(s < END_SYSTOLE, rise, fall)


def _area(beat: Any) -> Any:
    """Area of the cavity at the contraction ``beat`` over that at end-diastole."""
    return (1.0 + (EJECTION - 1.0) * np.asarray(beat)) ** 2


@lru_cache(maxsize=64)
def _beats(h: Heartbeat) -> dict[str, np.ndarray]:
    """What each beat of an irregular rhythm is: its R wave and systole in seconds, the contraction it
    starts from and reaches, and its stroke over a regular one."""
    rr = np.asarray(h.beats_ms) * 1e-3
    usual = h.rr_ms * 1e-3
    waves = np.concatenate([[0.0], np.cumsum(rr)])
    waves -= waves[h.before] + h.start * rr[h.before]
    last = np.concatenate([[usual], rr[:-1]])
    before = np.concatenate([[usual], last[:-1]])
    systole = END_SYSTOLE * usual + SYSTOLE_SLOPE * 1e-3 * (60.0 / last - 60.0 / usual)
    systole = np.minimum(systole, LONGEST_SYSTOLE * rr)
    kicks = np.asarray(h.kicks if h.kicks else np.ones(len(rr)), bool)
    want = 1 + INTERVAL_FORCE[0] * np.log(last / usual) + INTERVAL_FORCE[1] * np.log(before / usual)
    want = np.clip(want, 0.0, None) * (np.asarray(h.strengths) if h.strengths else 1.0)
    full = 1.0 - _area(1.0)
    start, peak = np.zeros(len(rr)), np.zeros(len(rr))
    slope = 1.0 - EJECTION
    left = 0.0
    for i in range(len(rr)):
        start[i] = left
        area = max(float(_area(left)) - want[i] * full, 0.0)
        peak[i] = max((1.0 - math.sqrt(area)) / slope, left)
        if peak[i] > STRONGEST:
            raise ValueError(
                f"beats_ms: beat {i} after intervals of {1e3 * before[i]:.0f} and {1e3 * last[i]:.0f} ms "
                f"would contract {peak[i]:.2f} times as much as a regular one; at most {STRONGEST} is drawn"
            )
        rest = (rr[i] - systole[i]) / usual
        left = max(float(h.filling.contraction(rest, rest, peak[i], kicks[i])), 0.0)
    stroke = (_area(start) - _area(peak)) / full
    return {
        "waves": waves, "rr": rr, "systole": systole, "start": start, "peak": peak,
        "stroke": stroke, "kicks": kicks,
    }  # fmt: skip


def expected_stroke(last: float, before: float) -> float:
    """The stroke of a beat over that of a regular one, after an interval of ``last`` and one of
    ``before`` it, over the regular interval."""
    return 1 + INTERVAL_FORCE[0] * math.log(last) + INTERVAL_FORCE[1] * math.log(before)


def _at(times: np.ndarray, h: Heartbeat) -> HeartState:
    """The state at real times of an irregular rhythm."""
    b = _beats(h)
    waves = b["waves"]
    if len(times) and not (times.min() >= waves[0] and times.max() < waves[-1]):
        raise ValueError(
            f"the rhythm covers {waves[0]:.2f} to {waves[-1]:.2f} s of the scan, which asks for "
            f"{times.min():.2f} to {times.max():.2f} s; give more beats_ms"
        )
    i = np.searchsorted(waves, times, side="right") - 1
    t, rr, systole = times - waves[i], b["rr"][i], b["systole"][i]
    early = t < systole
    share = np.where(
        early, END_SYSTOLE * t / systole,
        END_SYSTOLE + (1 - END_SYSTOLE) * (t - systole) / (rr - systole),
    )  # fmt: skip
    start, peak = b["start"][i], b["peak"][i]
    rise = start + (peak - start) * 0.5 * (1 - np.cos(math.pi * t / systole))
    usual = h.rr_ms * 1e-3
    fall = h.filling.contraction(
        np.maximum(t - systole, 0.0) / usual, (rr - systole) / usual, peak, b["kicks"][i]
    )
    beat = i - h.before
    # The share stays below 1, so that no rounding moves a time into the next beat.
    cycle = beat + np.minimum(share, 1.0 - 2.0**-40)
    return HeartState(cycle, np.where(early, rise, fall), beat, b["stroke"][i])


def true_waves(h: Heartbeat, until_s: float) -> np.ndarray:
    """The R waves in seconds from the start of the scan to past ``until_s``."""
    if h.regular:
        rr = h.rr_ms * 1e-3
        n = np.arange(math.ceil(h.start), math.ceil(until_s / rr + h.start) + 1)
        return (n - h.start) * rr
    waves = _beats(h)["waves"]
    return waves[waves >= 0]


def end_systoles(h: Heartbeat, until_s: float) -> np.ndarray:
    """The end-systole after each of :func:`true_waves` in seconds; that of the last is infinite in an
    irregular rhythm, which ends there."""
    waves = true_waves(h, until_s)
    if h.regular:
        return waves + END_SYSTOLE * h.rr_ms * 1e-3
    b = _beats(h)
    return waves + np.append(b["systole"], np.inf)[b["waves"] >= 0]


def _shots(times: np.ndarray) -> np.ndarray:
    """The number of the excitation of every entry: readouts of one excitation, as in a train, share its time."""
    return np.unique(times, return_inverse=True)[1].reshape(times.shape)


def real_times(times_s: Any, heartbeat: Heartbeat | None, tr_s: float) -> np.ndarray:
    """When the excitations that a sequence plays at ``times_s`` really happen. They differ only in a
    gated scan with ``beats_ms`` or ``triggers_s``: each group of ``shots_per_beat`` follows, after the
    gate, the first detected R wave that comes when the scanner is free again. Equal times are one excitation."""
    times = np.asarray(times_s, dtype=np.float64)
    h = heartbeat
    if h is None or h.gate_ms is None or (h.regular and h.triggers_s is None):
        return times
    gate, shots = h.gate_ms * 1e-3, h.shots_per_beat
    shot = _shots(times)
    groups = -(-(int(shot.max(initial=-1)) + 1) // shots)
    busy = gate + shots * tr_s
    waves = h.triggers_s
    if waves is None:
        waves = true_waves(h, 2.0 * groups * (busy + h.rr_ms * 1e-3))
    begin, free = [], -math.inf
    for wave in waves:
        if len(begin) == groups:
            break
        if wave >= free:
            begin.append(wave)
            free = wave + busy
    if len(begin) < groups:
        raise ValueError(
            f"{len(begin)} usable R waves for the {groups} groups of a gated scan; give more"
        )
    return np.asarray(begin)[shot // shots] + gate + (shot % shots) * tr_s


def heart_state(times_s: Any, heartbeat: Heartbeat, tr_s: float) -> HeartState:
    """The state of the heart when a sequence of repetition time ``tr_s`` excites at ``times_s``. A
    gated scan takes the waits of :func:`real_times` into account."""
    h = heartbeat
    times = np.asarray(times_s, dtype=np.float64)
    if not h.regular:
        return _at(real_times(times, h, tr_s), h)
    rr = h.rr_ms * 1e-3
    if h.gate_ms is None or h.triggers_s is not None:
        cycle = real_times(times, h, tr_s) / rr + h.start
        beat = np.floor(cycle).astype(np.int64)
    else:
        shot = _shots(times)
        cycle = (h.gate_ms * 1e-3 + shot % h.shots_per_beat * tr_s) / rr
        beat = shot // h.shots_per_beat
    return HeartState(cycle, contraction(cycle, h.filling), beat, np.ones(len(times)))
