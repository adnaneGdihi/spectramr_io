"""A phase-contrast volume gathered over real beats: when each line of every heart phase is read. SIMULATED.

The scan runs on without a wait. Between two R waves one segment of ``views`` lines is read over and over, each with
all its velocity encodings one after the other, and each phase takes the readout nearest to it afterwards
(``cine_order.retrospective_plan``). So the lines of a phase come from other beats, with their own speed and history,
and two phases may share a readout, whose noise they then share.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from spectramr_io.cine_order import played, retrospective_plan
from spectramr_io.eddy_order import in_turn
from spectramr_io.volume_flow import Instant, VolumeFlow, instants

__all__ = ["Readouts", "plan"]


@dataclass(frozen=True, eq=False)
class Readouts:
    """``times`` ``(phase, line)`` in seconds since the start and ``number`` ``(phase, line)`` of the readout that
    each of the ``taken`` lines, out of ``lines``, comes from. ``step_s`` lies between two encodings."""

    taken: np.ndarray
    lines: int
    times: np.ndarray
    number: np.ndarray
    step_s: float
    encodings: int
    #: The line, out of ``taken``, of every readout of the scan.
    order: np.ndarray

    def clocks(self, encoding: int) -> np.ndarray:
        """``(phase, line)`` of all lines: when each is excited, NaN for one that is not read."""
        out = np.full((len(self.times), self.lines), np.nan)
        out[:, self.taken] = self.times + encoding * self.step_s
        return out

    def carried(self, files: Any, errors: Any) -> list[np.ndarray]:
        """For each encoding ``(phase, line, term, 3)`` of all lines: ``eddy_order.CarriedErrors.carried``."""
        lags = in_turn(files, errors, self.taken[self.order])
        out = [np.zeros((len(self.number), self.lines, *lag.shape[1:])) for lag in lags]
        for one, lag in zip(out, lags, strict=True):
            one[:, self.taken] = lag[self.number]
        return out

    def numbers(self, device: Any) -> Any:
        """``(phase, line)`` int64 of all lines: the readout of each, -1 for one that is not read."""
        import torch

        out = np.full((len(self.number), self.lines), -1, dtype=np.int64)
        out[:, self.taken] = self.number
        return torch.as_tensor(out, device=device)

    def share_noise(self, noise: Any) -> None:
        """Gives each line of ``(phase, coil, line, nx)`` the noise of the first phase with its readout."""
        import torch

        # (phase, line): the first phase whose readout of the line is this one.
        first = (self.number[:, None] == self.number[None]).argmax(1)
        phase, line = np.nonzero(first != np.arange(len(first))[:, None])
        on = lambda v: torch.as_tensor(v, device=noise.device)  # noqa: E731
        at = on(self.taken[line])
        noise[on(phase), :, at] = noise[on(first[phase, line]), :, at]

    def truth(self, flow: VolumeFlow) -> VolumeFlow:
        """The flow whose ``frame`` ``p`` is the mean over all readouts of phase ``p``: of the speed on the axes and,
        with walls, of the area of each lumen and its growth."""
        times = np.stack([self.clocks(e)[:, self.taken] for e in range(self.encodings)], 1)
        found, which = instants(times.ravel(), flow.heartbeat, flow.frames, self.step_s)
        which = which.reshape(len(times), -1)
        share = np.stack([np.bincount(row, minlength=len(found)) for row in which]) / which.shape[1]
        speed = np.stack([flow.axis_cm_s(state) for state in found])
        still = {"waves_cm_s": (share @ speed).T, "heartbeat": None, "frame": None, "clock_s": None}
        wall = flow.wall
        if wall is None:
            return replace(flow, **still)

        def of(state: Any, which: int) -> np.ndarray:
            if isinstance(state, Instant):
                return wall.beats[which][:, state.beat + wall.heartbeat.before, state.frame]
            return (wall.area, wall.rate)[which][:, state]

        area, rate = ((share @ np.stack([of(s, i) for s in found])).T for i in (0, 1))
        fixed = {"area": area, "rate": rate, "beats": None, "heartbeat": None}
        rings = wall.taken
        if rings is not None:
            rings = replace(rings, **still, wall=replace(rings.wall, **fixed))
        return replace(flow, **still, wall=replace(wall, **fixed, taken=rings))


def plan(flow: VolumeFlow, read: np.ndarray, views: Any, tr_s: float) -> Readouts:
    """The readouts of the lines of ``read`` ``(phase, encoding, nz, ny)`` bool, ``views`` of them to a beat."""
    what = "acquire_volume_phase_contrast: views"
    if isinstance(views, bool) or not isinstance(views, int | np.integer) or views < 1:
        raise ValueError(f"{what} must be a whole number of lines for each beat, got {views!r}")
    h = flow.heartbeat
    if h is None or flow.frame is not None:
        raise ValueError(f"{what} needs a flow with a heartbeat and frame=None")
    if h.gate_ms is not None or h.shots_per_beat != 1:
        raise ValueError(
            f"{what}: the scan waits for no R wave; leave gate_ms and shots_per_beat out"
        )
    if (read != read[:1, :1]).any():
        raise ValueError(
            f"{what}: a scan of real beats reads one pattern; give sampling as (nz, ny)"
        )
    taken, encodings = np.flatnonzero(read[0, 0]), read.shape[1]
    frame, line, time, readout = retrospective_plan(
        len(taken), flow.frames, encodings * tr_s, int(views), h
    )
    times, number = np.empty((flow.frames, len(taken))), np.empty((flow.frames, len(taken)), int)
    times[frame, line], number[frame, line] = time, readout
    order, _ = played(
        "retrospective", line, time, encodings * tr_s, (len(taken), int(views), h)
    )
    return Readouts(taken, read[0, 0].size, times, number, tr_s, encodings, order)
