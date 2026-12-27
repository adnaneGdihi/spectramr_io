"""When each line of a cine is read: frame after frame, after every R wave, or sorted afterwards."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np

from spectramr_io.heart_rhythm import Heartbeat, real_times, true_waves
from spectramr_io.pulseq import PulseqSequence

__all__ = ["ORDERS", "measured_phase", "played", "retrospective_plan", "rows_of"]


def rows_of(seq: PulseqSequence, ny: int, fov_y_mm: float) -> tuple[np.ndarray, float, int]:
    """The readout that reads each row of one frame, the repetition time and the samples of a line."""
    events = seq.timeline()
    row = [round(float(e.k[len(e.k) // 2][1]) * fov_y_mm * 1e-3) + ny // 2 for e in events]
    if sorted(row) != list(range(ny)):
        raise ValueError(f"a cine needs a sequence that reads each of the {ny} lines once")
    times = [e.t_excitation_s for e in events]
    if len(set(times)) != len(times):
        raise ValueError("a cine needs an excitation for each line; an echo train has fewer")
    if len({len(e.k) for e in events}) != 1:
        raise ValueError("a cine needs readouts of one length")
    return np.argsort(row), float(events[0].tr_s), len(events[0].k)


def _real_time(ny: int, frames: int, tr_s: float, acceleration: int) -> tuple[np.ndarray, ...]:
    """``(frame, row, time)`` of every readout: frame after frame, each a comb of every
    ``acceleration``-th line that moves by one from frame to frame."""
    at = [(f, r) for f in range(frames) for r in range(f % acceleration, ny, acceleration)]
    frame, row = np.asarray(at).T
    return frame, row, np.arange(len(at)) * tr_s


def _segments(ny: int, views: int) -> list[np.ndarray]:
    """Lines read in one beat: every ``n``-th of k-space, so that each segment spans it."""
    count = -(-ny // views)
    return [np.arange(i, ny, count) for i in range(count)]


def _waves(h: Heartbeat, until_s: float) -> np.ndarray:
    """The R waves that the scanner sees."""
    waves = true_waves(h, until_s) if h.triggers_s is None else np.asarray(h.triggers_s)
    return waves[waves >= 0]


def _prospective(
    ny: int, frames: int, tr_s: float, views: int, h: Heartbeat
) -> tuple[np.ndarray, ...]:
    """After each wave, and the delay ``gate_ms``, one segment of every frame in turn."""
    if h.gate_ms is None:
        raise ValueError("a prospective cine needs a heartbeat with gate_ms, 0 for none")
    segments = _segments(ny, views)
    span = frames * views * tr_s + h.gate_ms * 1e-3
    if span > h.rr_ms * 1e-3:
        raise ValueError(
            f"{frames} frames of {views} lines take {1e3 * span:.0f} ms of a beat of {h.rr_ms} ms"
        )
    shots = frames * views
    # Waits are part of this scan in a regular rhythm too, so its waves are listed.
    if h.regular and h.triggers_s is None:
        waves = true_waves(h, 2.0 * (len(segments) + 1) * (span + h.rr_ms * 1e-3))
        h = replace(h, triggers_s=tuple(waves.tolist()))
    slots = np.arange(len(segments) * shots) * tr_s
    times = real_times(slots, replace(h, shots_per_beat=shots), tr_s).reshape(-1, frames, views)
    at = [
        (f, row, times[s, f, v])
        for s, rows in enumerate(segments) for f in range(frames) for v, row in enumerate(rows)
    ]  # fmt: skip
    frame, row, time = (np.asarray(v) for v in zip(*at, strict=True))
    return frame, row, time


def measured_phase(times_s: Any, waves_s: Any) -> tuple[np.ndarray, np.ndarray]:
    """What a retrospective reconstruction makes of the times: the number of the detected wave before
    each, and the share of the time to the next one. -1 and NaN before the first and after the last."""
    times, waves = np.asarray(times_s, np.float64), np.asarray(waves_s, np.float64)
    if len(waves) < 2:
        raise ValueError("retrospective gating needs two R waves")
    i = np.searchsorted(waves, times, side="right") - 1
    inside = (i >= 0) & (i < len(waves) - 1)
    j = np.where(inside, i, 0)
    share = np.where(inside, (times - waves[j]) / (waves[j + 1] - waves[j]), np.nan)
    return np.where(inside, i, -1), share


def _beats(lines: int, tr_s: float, views: int, heartbeat: Heartbeat) -> tuple[Any, ...]:
    """Of a scan that runs on: its segments, the time of each readout, the first readout of the beat of each
    segment and of the one after, and the measured phase."""
    segments = _segments(lines, views)
    count = len(segments)
    waves = _waves(heartbeat, 2.0 * (count + 2) * heartbeat.rr_ms * 1e-3)
    if len(waves) < count + 1:
        raise ValueError(
            f"{len(waves)} R waves for the {count} segments of a retrospective cine; give more"
        )
    times = np.arange(int(np.ceil(waves[count] / tr_s)) + 1) * tr_s
    wave, share = measured_phase(times, waves[: count + 1])
    # The readouts before the first wave and after the last belong to no beat.
    edges = np.searchsorted(np.where(wave < 0, np.where(times < waves[0], -1, count), wave),
                            np.arange(count + 1))  # fmt: skip
    return segments, times, edges, share


def retrospective_plan(
    lines: int, frames: int, tr_s: float, views: int, heartbeat: Heartbeat
) -> tuple[np.ndarray, ...]:
    """``(frame, line, time, readout)`` of a retrospective cine that needs each of ``lines`` in each of
    ``frames``. The scan runs on, one readout every ``tr_s``: between two detected waves one segment of ``views``
    lines is read over and over, and the next one after. Each line of a frame is the readout nearest to it
    in measured phase. ``readout`` counts them from the start of the scan: two frames may take the same one,
    with the same noise."""
    segments, times, edges, share = _beats(lines, tr_s, views, heartbeat)
    middle, rows, picked = (np.arange(frames) + 0.5) / frames, np.concatenate(segments), []
    for s, segment in enumerate(segments):
        n, first, held = len(segment), edges[s], edges[s + 1] - edges[s]
        if held < n:
            raise ValueError(f"beat {s} is too short for {n} lines; use fewer views")
        # (pass over the segment, line); the last pass may be cut short.
        read = first + np.arange(-(-held // n) * n).reshape(-1, n)
        there = read < edges[s + 1]
        off = np.abs(share[np.minimum(read, edges[s + 1] - 1)][..., None] - middle)
        off = np.where(there[..., None], np.minimum(off, 1 - off), np.inf)
        picked.append(read[off.argmin(0), np.arange(n)[:, None]].reshape(-1))
    readout = np.concatenate(picked)
    frame, line = np.tile(np.arange(frames), len(rows)), np.repeat(rows, frames)
    return frame, line, times[readout], readout


def _retrospective(*given: Any) -> tuple[np.ndarray, ...]:
    return retrospective_plan(*given)[:3]


def played(
    mode: str, row: np.ndarray, time: np.ndarray, tr_s: float, retrospective: tuple | None
) -> tuple[np.ndarray, np.ndarray]:
    """The line of every pulse of a scan, those that no frame takes included, and the pulse of each readout at
    ``time`` that reads ``row``. While a gate waits, the line before it is repeated. ``retrospective`` are the
    lines, the views and the heartbeat of that mode."""
    if mode == "retrospective":
        lines, views, heartbeat = retrospective
        segments, times, edges, _ = _beats(lines, tr_s, views, heartbeat)
        rows = np.resize(segments[0], len(times))
        for segment, first, last in zip(segments, edges, [*edges[1:-1], len(times)], strict=False):
            rows[first:last] = np.resize(segment, last - first)
        return rows, np.round(time / tr_s).astype(int)
    _, one, back = np.unique(time, return_index=True, return_inverse=True)
    apart = np.maximum(np.round(np.diff(time[one]) / tr_s).astype(int), 1)
    pulse = np.concatenate([[0], np.cumsum(apart)])
    return np.repeat(row[one], np.append(apart, 1)), pulse[back.reshape(-1)]


#: How the lines of a cine are ordered in time.
ORDERS: dict[str, Callable] = {
    "real_time": _real_time,
    "prospective": _prospective,
    "retrospective": _retrospective,
}
