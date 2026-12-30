r"""Blood moving through a slab: its velocity, and the pulses it has seen. SIMULATED.

:class:`VolumeFlow` lists the moving cells of a stack of layers. A cell belongs to a vessel, whose
speed on the axis follows a waveform ``w(t)``, and moves with ``w(t)`` times a vector of its own. It
is the ``flow`` of ``scanner_volume.play_volume`` and ``scanner_closed.scan_volume``;
``vessel_volume.vessel_flow`` makes one for the vessels of a patient.

**The excitation history.** Blood enters the slab at equilibrium and moves along a streamline of its
vessel, so what it has seen follows from the way behind it. A cell needs the displacement ``x`` of
the axis (``travel_mm``) since its blood entered. With ``D_n`` the integral of ``w`` over the last
``n`` repetitions, blood with ``D_n <= x < D_(n+1)`` saw ``n`` pulses before this one, and its
longitudinal magnetisation is that of a spoiled gradient echo after ``n`` excitations,

.. math:: M_n = M_{ss} + (1 - M_{ss}) (E_1 \cos\alpha)^n, \quad
          M_{ss} = (1 - E_1) / (1 - E_1 \cos\alpha) .

A cell holds the mean over its own length of the path. ``w`` is that of the beat, so blood that
crossed the slab in diastole saw more pulses than blood that crossed it in systole.

**Flow that reverses.** Blood that turns round is followed back and forth along its streamline, and in
and out of the slab: it is excited by the pulses that find it inside and recovers between all of them,

.. math:: M = 1 - \sum_{j \ge 1} E_1^j (1 - \cos\alpha) \cos^{N_{j-1}}\!\alpha \; [\text{inside } j \text{ pulses ago}] ,

with ``N_j`` the pulses it was inside for among the last ``j``. Blood that left keeps what it has left of
its saturation, whichever face it comes back by. ``onward_mm`` then gives the way to the other face.

Each streamline enters at its own place on the face. Assumed: pulses every TR, also between the heart phases of a gated scan; the whole slab excited
alike; the flip angle and T1 of a cell hold on its whole way; in an irregular rhythm all vessels follow the
stroke of the beat (``beat_ways``); transverse magnetisation gone before
the next pulse; blood stays on its streamline (no mixing, no turbulence).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

import numpy as np

from spectramr_io.beat_ways import BeatClock, paces
from spectramr_io.heart_rhythm import Heartbeat, heart_state

__all__ = ["Instant", "VolumeFlow", "instants", "stack_identity"]

#: What is left of the way to the steady state when the history of a cell is cut.
_LEFT = 1e-9
#: Pulses taken at once.
_CHUNK = 64
#: Places along a cell at which the history of a flow that reverses is followed.
_PLACES = 8
#: Phases whose enhancement a flow keeps, of 24 bytes a cell each.
_KEPT = 32
#: Bytes that the histories of an irregular rhythm may take when kept, and cells whose histories are made at once.
_BEATS, _TOGETHER = 1 << 29, 1 << 16


def stack_identity(layers: Any) -> dict:
    """Whose layers these are, at which heights and with which painted vessels, as the records of the
    maps tell; None where a record does not."""
    names = ("anatomy", "pathology", "seed", "body_size")
    painted = layers[0].record.get("vessel_paths", {})
    nets = layers[0].record.get("vessel_nets", {})
    return {
        "vessels": {n: [p.points_mm.tolist(), p.radius_mm] for n, p in sorted(painted.items())},
        "patient": [layers[0].record.get(n) for n in names],
        "z_mm": [m.record.get("volume", {}).get("z_mm") for m in layers],
    } | ({"nets": {n: v.record() for n, v in nets.items()}} if nets else {})


class Instant(NamedTuple):
    """The middle in time of ``frame`` in ``beat`` of an irregular rhythm, where the blood moves ``pace`` times as
    fast as in a regular beat (``beat_ways``)."""

    frame: int
    beat: int
    pace: float


def instants(
    times_s: Any, heartbeat: Heartbeat, frames: int, tr_s: float
) -> tuple[list[Any], np.ndarray]:
    """The distinct states of flowing blood at the excitations ``times_s`` and which one each has: the
    frame of a regular beat, an :class:`Instant` of an irregular rhythm."""
    state = heart_state(times_s, heartbeat, tr_s)
    frame = np.floor(np.asarray(state.cycle) * frames).astype(int) % frames
    if heartbeat.regular:
        distinct, which = np.unique(frame, return_inverse=True)
        return distinct.tolist(), which
    _, first, which = np.unique(state.beat * frames + frame, return_index=True, return_inverse=True)
    pace = paces(heartbeat, frames)[state.beat[first] + heartbeat.before, frame[first]].tolist()
    return [
        Instant(int(frame[i]), int(state.beat[i]), p) for i, p in zip(first, pace, strict=True)
    ], which


class Instants(NamedTuple):
    """Many :class:`Instant` as arrays, for a flow that :meth:`VolumeFlow.many` made for them."""

    frame: np.ndarray
    beat: np.ndarray
    pace: np.ndarray


def _same(a: Any, b: Any) -> bool:
    import torch

    return a.dtype == b.dtype and a.device == b.device and torch.equal(a, b)


@dataclass(frozen=True, eq=False)
class VolumeFlow:
    """``n`` moving cells of a stack of ``shape`` ``(layers, h, w)``: ``cells`` int64 ``(n,)`` their
    flat indices, ``unit`` float32 ``(3, n)`` their velocity along x, y and z over the speed on the
    axis of their ``vessel`` (int64 ``(n,)``), a row of ``waves_cm_s`` ``(vessel, frame)``, whose
    frames are spread evenly over a beat. A negative speed runs against ``unit``.

    ``travel_mm`` float64 ``(2, n)`` is what the axis moves while blood comes from the face of the
    slab to the near and to the far end of the cell; infinite: blood that never was outside.
    ``onward_mm``, alike, is what it moves from the far and from the near end of the cell to where blood
    leaves the slab, infinite where the vessel ends inside. A flow with a negative speed needs it.

    ``spread`` float32 ``(n,)`` is the standard deviation of the velocity inside a cell, along every axis,
    over the speed on the axis (``turbulence``); ``onset_cm_s`` ``(vessel,)`` the speed on the axis at which
    it begins. ``wall``, a ``vessel_wall.Wall``, are walls that move. Where the branches of a vessel have waveforms of
    their own, ``vessel`` numbers these and ``group`` ``(waveform,)`` their vessels (``vessel_waves``).

    With a ``heartbeat`` the history follows the beat; ``frame`` then is one phase of a gated scan,
    and with ``frame=None`` each readout takes the frame its excitation falls in, at the seconds ``clock_s`` of
    each excitation of the sequence, or without them at the times of the file. Without a
    ``heartbeat`` the flow is steady at ``frame``, or with ``frame=None`` at the mean over the beat.

    ``placed_s`` is how long after each excitation the blood of a cell is at its place with its velocity; before and after
    it moves on a straight line."""

    shape: tuple[int, int, int]
    cells: Any
    unit: Any
    vessel: Any
    waves_cm_s: Any
    travel_mm: Any
    heartbeat: Heartbeat | None = None
    frame: int | None = None
    velocity_phase: bool = True
    inflow: bool = True
    record: dict = field(default_factory=dict)
    onward_mm: Any = None
    spread: Any = None
    onset_cm_s: Any = None
    wall: Any = None
    clock_s: Any = None
    group: Any = None
    placed_s: float = 0.0
    # The last enhancement of each frame: the encodings of a phase-contrast scan ask for the same one.
    _last: dict = field(default_factory=dict, init=False, repr=False)
    # A ``wall_history.Drift``: what moving walls do to the way of the blood.
    _drift: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        import torch

        waves = np.atleast_2d(np.array(self.waves_cm_s, dtype=np.float64))
        waves.setflags(write=False)
        object.__setattr__(self, "waves_cm_s", waves)
        n = len(self.cells)
        want = {
            "cells": (torch.int64, (n,)), "unit": (torch.float32, (3, n)),
            "vessel": (torch.int64, (n,)), "travel_mm": (torch.float64, (2, n)),
        }  # fmt: skip
        if self.onward_mm is not None:
            want["onward_mm"] = want["travel_mm"]
        if self.spread is not None:
            want["spread"] = (torch.float32, (n,))
            onset = np.zeros(len(waves)) if self.onset_cm_s is None else self.onset_cm_s
            onset = np.array(onset, dtype=np.float64)
            onset.setflags(write=False)
            object.__setattr__(self, "onset_cm_s", onset)
            if onset.shape != (len(waves),) or not (np.isfinite(onset) & (onset >= 0)).all():
                raise ValueError("VolumeFlow: onset_cm_s needs a speed >= 0 for every vessel")
        for name, (dtype, shape) in want.items():
            v = getattr(self, name)
            if v.dtype != dtype or tuple(v.shape) != shape or v.device != self.cells.device:
                raise ValueError(f"VolumeFlow: {name} must be {dtype} {shape} on one device")
        if not np.isfinite(waves).all():
            raise ValueError("VolumeFlow: a speed must be finite")
        if self.heartbeat is not None and not self.heartbeat.regular and self.frame is not None:
            raise ValueError(
                "VolumeFlow: a frame is a phase of a regular beat; beats_ms needs frame=None"
            )
        if self.clock_s is not None:
            clock = np.array(self.clock_s, dtype=np.float64)
            if self.heartbeat is None or self.frame is not None or clock.ndim != 1:
                raise ValueError(
                    "VolumeFlow: clock_s (excitation,) needs a heartbeat and frame=None"
                )
            clock.setflags(write=False)
            object.__setattr__(self, "clock_s", clock)
        if self.wall is not None and self.wall.heartbeat != self.heartbeat:
            raise ValueError(
                "VolumeFlow: the walls move with another heartbeat; call vessel_flow again"
            )
        if (waves < 0).any() and self.onward_mm is None:
            raise ValueError("VolumeFlow: a flow that reverses (a negative speed) needs onward_mm")
        if self.frame is not None and not 0 <= self.frame < self.frames:
            raise ValueError(f"frame must be in [0, {self.frames}), got {self.frame}")
        if not n:
            return
        near, far = self.travel_mm
        inside = (self.cells >= 0) & (self.cells < math.prod(self.shape))
        good = inside & self.unit.isfinite().all(0) & (near >= 0) & (far > near)
        good &= (self.vessel >= 0) & (self.vessel < len(waves))
        good |= near.isinf() & far.isinf() & inside
        if self.spread is not None:
            good &= self.spread.isfinite() & (self.spread >= 0)
        if self.onward_mm is not None:
            ahead, all_ = self.onward_mm
            good &= ((ahead >= 0) & (all_ > ahead)) | (ahead.isinf() & all_.isinf())
        if not bool(good.all()) or len(torch.unique(self.cells)) != n:
            raise ValueError("VolumeFlow: a cell is outside the stack, listed twice or malformed")

    @property
    def frames(self) -> int:
        return int(self.waves_cm_s.shape[1])

    def only(self, own: Any) -> VolumeFlow:
        """The flow of its cells number ``own`` ``(m,)``, rising; itself where these are all."""
        if len(own) == len(self.cells):
            return self
        onward = None if self.onward_mm is None else self.onward_mm[:, own]
        return replace(
            self, cells=self.cells[own], unit=self.unit[:, own], vessel=self.vessel[own],
            travel_mm=self.travel_mm[:, own], onward_mm=onward,
            spread=None if self.spread is None else self.spread[own],
            wall=None if self.wall is None else self.wall.only(own),
        )  # fmt: skip

    def at_clock(self, clock_s: Any) -> VolumeFlow:
        """The flow whose excitations happen at ``clock_s``. It keeps its histories with this one."""
        out = replace(self, clock_s=clock_s)
        object.__setattr__(out, "_last", self._last)
        return out

    def _but(self, **fields: Any) -> VolumeFlow:
        """A copy with other ``fields`` for speeds and histories, unchecked."""
        out = copy(self)
        for name, value in {"_last": {}, "_drift": None, **fields}.items():
            object.__setattr__(out, name, value)
        return out

    def many(self, states: Sequence[Instant]) -> tuple[VolumeFlow, Instants]:
        """This flow once for each of ``S`` ``states``, as one of ``S n`` cells in ``S`` times the vessels, and what
        to give it as ``frame``. It serves speeds and histories, not a scan."""
        import torch

        count, vessels = len(states), len(self.waves_cm_s)
        n = len(self.cells)
        shift = torch.arange(count, device=self.vessel.device).repeat_interleave(n) * vessels
        rows = {
            "vessel": self.vessel.repeat(count) + shift, "travel_mm": self.travel_mm.repeat(1, count),
            "onward_mm": None if self.onward_mm is None else self.onward_mm.repeat(1, count),
            "spread": None if self.spread is None else self.spread.repeat(count),
            "onset_cm_s": None if self.spread is None else np.tile(self.onset_cm_s, count),
            "wall": None if self.wall is None else self.wall.many(count),
        }  # fmt: skip
        return self._but(**rows), Instants(*(np.array(v) for v in zip(*states, strict=True)))

    def histories(self, states: Sequence[Instant], *, tr_s: float, flip_rad: Any, t1_s: Any) -> Any:
        """``(state, n)`` float32: :meth:`enhancement` of many ``states`` at once. They are kept while they
        take less than ``_BEATS`` bytes: phases and encodings of a scan share most."""
        import torch

        n = len(self.cells)
        code = np.array([(s.beat + self.heartbeat.before) * self.frames + s.frame for s in states])
        last = self._last.get("beats")
        if not last or last[0] != tr_s or not all(map(_same, last[1], (flip_rad, t1_s))):
            last = tr_s, (flip_rad.clone(), t1_s.clone()), {}, []
        _, _, place, blocks = last
        new = [i for i, c in enumerate(code.tolist()) if c not in place]
        # Moving walls need four times the memory.
        step = max(1, (_TOGETHER if self.wall is None else _TOGETHER // 4) // max(n, 1))
        for i in range(0, len(new), step):
            some = new[i : i + step]
            flow, at = self.many([states[j] for j in some])
            own = [v.repeat(len(some)) for v in (flip_rad, t1_s)]
            out = flow._enhancement(at, tr_s, *own).float().view(len(some), n)
            place.update({int(code[j]): len(place) + k for k, j in enumerate(some)})
            blocks.append(out)
        blocks[:] = [torch.cat(blocks)] if len(blocks) > 1 else blocks
        if blocks[0].nbytes <= _BEATS:
            self._last["beats"] = last
        else:
            self._last.pop("beats", None)
        return blocks[0][torch.tensor([place[c] for c in code.tolist()], device=self.vessel.device)]

    def axis_cm_s(self, frame: int | Instant | Instants | None) -> np.ndarray:
        """``(vessel,)`` the speed on each axis at ``frame``; None: the mean over the beat."""
        if isinstance(frame, Instants):
            return (self.waves_cm_s[:, frame.frame] * frame.pace).T.ravel()
        if isinstance(frame, Instant):
            return self.waves_cm_s[:, frame.frame] * frame.pace
        return self.waves_cm_s.mean(1) if frame is None else self.waves_cm_s[:, frame]

    def velocity(self, frame: int | Instant | None) -> Any:
        """``(3, n)`` float32 cm/s of ``frame``; None: the mean over the beat."""
        import torch

        if self.wall is not None:
            return self.unit * self.cell_cm_s(frame).float()
        w = self.axis_cm_s(frame)
        w = torch.tensor(w, dtype=torch.float32, device=self.unit.device)
        return self.unit * w[self.vessel]

    def cell_cm_s(self, frame: int | Instant | None) -> Any:
        """``(n,)`` float64: what multiplies the ``unit`` of each cell at ``frame``."""
        import torch

        if self.wall is not None:
            return self.wall.speed_cm_s(self.vessel, self.waves_cm_s, frame)
        return torch.tensor(self.axis_cm_s(frame), device=self.unit.device)[self.vessel]

    def placed(self, placed_s: float) -> VolumeFlow:
        """This flow with its blood at its place ``placed_s`` after each excitation, and the histories kept so far."""
        out = replace(self, placed_s=placed_s)
        out._last.update({k: v for k, v in self._last.items() if k != "taken"})
        return out

    def taken(self) -> VolumeFlow:
        """The flow of the blood that moving walls let into the cells around the vessels, at this ``frame``."""
        if self.clock_s is not None:
            still = replace(self, clock_s=None)
            object.__setattr__(still, "_last", self._last)
            return still.taken().at_clock(self.clock_s)
        if "taken" not in self._last:  # kept, as it keeps its own history
            self._last["taken"] = replace(
                self.wall.taken, waves_cm_s=self.waves_cm_s, heartbeat=self.heartbeat,
                frame=self.frame, velocity_phase=self.velocity_phase, inflow=self.inflow,
                placed_s=self.placed_s,
            )  # fmt: skip
        return self._last["taken"]

    def spread_cm_s(self, frame: int | Instant | None) -> Any:
        """``(n,)`` float64: the standard deviation of the velocity in each cell, along every axis, at ``frame``."""
        import torch

        if self.spread is None:
            return torch.zeros(len(self.cells), dtype=torch.float64, device=self.unit.device)
        return self._spread_at(self.axis_cm_s(frame))

    def widest_cm_s(self) -> Any:
        """``(n,)`` float64: the largest :meth:`spread_cm_s` of any frame."""
        return self._spread_at(self.waves_cm_s.max(1))

    def _spread_at(self, axis_cm_s: np.ndarray) -> Any:
        import torch

        w = np.where(axis_cm_s > self.onset_cm_s, axis_cm_s, 0.0)
        return self.spread.double() * torch.tensor(w, device=self.unit.device)[self.vessel]

    def on_grid(self, frame: int | None) -> Any:
        """``(3, layers, h, w)`` float32 cm/s of ``frame``, 0 where nothing moves."""
        out = self.unit.new_zeros((3, math.prod(self.shape)))
        out[:, self.cells] = self.velocity(frame)
        return out.unflatten(1, self.shape)

    def through_cm_s(self, frame: int | None) -> Any:
        """``(vessel, layer)`` float64: the velocity along z summed over the blood of each layer, in cells. Times
        the area of a cell it is the volume flow through the layer."""
        import torch

        from spectramr_io.vessel_net import summed

        size = math.prod(self.shape[1:])
        out = self.unit.new_zeros(len(self.waves_cm_s) * self.shape[0], dtype=torch.float64)
        for part in (self,) if self.wall is None else (self, self.taken()):
            speed = part.velocity(frame)[2].double()
            if part.wall is not None:
                speed = speed * part.wall.share(part.vessel, frame)
            row = part.vessel * self.shape[0] + part.cells // size
            used, of = torch.unique(row, return_inverse=True)
            out[used] += summed(of)(speed)
        out = out.view(-1, self.shape[0])
        if self.group is None:
            return out
        of = torch.nn.functional.one_hot(torch.as_tensor(self.group, device=out.device))
        return of.to(out).T @ out

    def moved_mm(
        self, frame: int | Instant | None, tr_s: float, pulses: int, scale: tuple | None = None
    ) -> np.ndarray:
        """``D_n`` ``(vessel, pulses + 1)``: how far each axis moved over the last ``n`` repetitions,
        at ``frame``; less where it reversed. ``scale`` ``((vessel, frame), (vessel, beat, frame))`` multiplies the
        speeds of a regular beat and those of the real beats."""
        waves = self.waves_cm_s if scale is None else self.waves_cm_s * scale[0]
        back = np.arange(pulses + 1) * float(tr_s)
        if self.heartbeat is None or frame is None:
            return 10.0 * self.axis_cm_s(frame)[:, None] * back
        if isinstance(frame, Instants):
            clock = BeatClock(self.heartbeat, self.frames, frame.beat, frame.frame, back[-1])
            speed = waves[:, None] * clock.pace
            if scale is not None:
                speed[:, clock.early :] *= scale[1] / scale[0][:, None]
            ways = np.stack([10.0 * clock.way(v, back) for v in speed], 1)  # (state, vessel, pulse)
            onward = (waves >= 0).all(1)
            ways[:, onward] = np.maximum.accumulate(ways[:, onward], axis=2)
            return ways.reshape(-1, len(back))
        if isinstance(frame, Instant):
            clock = BeatClock(self.heartbeat, self.frames, frame.beat, frame.frame, back[-1])
            speed = waves[:, None] * clock.pace
            if scale is not None:
                speed[:, clock.early :] *= scale[1] / scale[0][:, None]
            ways = [10.0 * clock.way(v, back) for v in speed]
            return np.stack([
                way if (w < 0).any() else np.maximum.accumulate(way)
                for w, way in zip(waves, ways, strict=True)
            ])  # fmt: skip
        beat = self.heartbeat.rr_ms * 1e-3
        edges = np.arange(self.frames + 1) / self.frames * beat
        now = (frame + 0.5) / self.frames * beat
        out = []
        for w in waves:
            total = np.concatenate([[0.0], np.cumsum(w) * beat / self.frames])
            at = lambda t: np.floor(t / beat) * total[-1] + np.interp(t % beat, edges, total)  # noqa: E731
            way = 10.0 * (at(now) - at(now - back))
            out.append(way if (w < 0).any() else np.maximum.accumulate(way))
        return np.stack(out)

    def enhancement(
        self, frame: int | Instant | None, *, tr_s: float, flip_rad: Any, t1_s: Any
    ) -> Any:
        """``(n,)`` float64: the magnetisation the pulse finds in each cell over that of blood at
        rest. ``flip_rad`` and ``t1_s`` are ``(n,)``. The last result of a ``frame`` is kept: an
        :class:`Instant` names its beat too, and rhythm and waveform belong to this object."""
        last = self._last.get(frame)
        if last and last[0] == tr_s and all(map(_same, last[1], (flip_rad, t1_s))):
            return last[2]
        out = self._enhancement(frame, tr_s, flip_rad, t1_s)
        self._last.pop(frame, None)
        if len(self._last) >= _KEPT:
            del self._last[next(iter(self._last))]
        self._last[frame] = tr_s, (flip_rad.clone(), t1_s.clone()), out
        return out

    def _enhancement(
        self, frame: int | Instant | None, tr_s: float, flip_rad: Any, t1_s: Any
    ) -> Any:
        import torch

        if self.wall is not None:
            still = self.wall.history(self, frame)
            return still._enhancement(frame, tr_s, flip_rad, t1_s)
        turning = np.flatnonzero((self.waves_cm_s < 0).any(axis=1))
        if len(turning):
            own = torch.isin(
                self.vessel % len(self.waves_cm_s),
                torch.as_tensor(turning, device=self.vessel.device),
            )
            out = torch.ones_like(t1_s, dtype=torch.float64)
            for some, seen in ((~own, self._one_way), (own, self._back_and_forth)):
                if bool(some.any()):
                    out[some] = seen(some, frame, tr_s, flip_rad[some], t1_s[some])
            return out
        return self._one_way(slice(None), frame, tr_s, flip_rad, t1_s)

    def _one_way(
        self, some: Any, frame: int | Instant | None, tr_s: float, flip_rad: Any, t1_s: Any
    ) -> Any:
        """:meth:`enhancement` of the cells ``some`` of vessels whose flow does not reverse."""
        import torch

        vessel = self.vessel[some]
        e1 = torch.exp(-float(tr_s) / t1_s.double())
        a = torch.cos(flip_rad.double()) * e1
        steady = (1 - e1) / (1 - a)
        near, far = self.travel_mm[:, some]
        fresh = far.isfinite()
        if not len(fresh):
            return a
        reach, most = torch.stack([torch.where(fresh, far, 0.0).max(), a.abs().max()]).tolist()
        count = max(1, math.ceil(math.log(_LEFT) / math.log(min(max(most, 1e-9), 1 - 1e-6))))
        drift = self._drift and self._drift.ways(self, some, frame, tr_s, count)
        if drift is None:
            moved = self.moved_mm(frame, tr_s, count)
        else:
            moved, reach = drift.bounds(reach)[0], reach * drift.widest
        few = isinstance(frame, Instants) and drift is None
        over = np.flatnonzero((moved >= reach).all(0))
        count = min(count, int(over[0])) if len(over) else count
        rows = torch.as_tensor(moved[:, : count + 1], device=a.device)
        if few:
            edges = rows.T
        elif drift is None:
            edges = rows[vessel].T
        else:  # blood that left has gone
            face = torch.where(fresh, (near + far) / 2, 0.0)
            edges = drift(slice(0, count + 1), face).cummax(0)[0]
        excess = torch.zeros_like(a)
        for i in range(0, count, _CHUNK):
            at = edges[i : i + _CHUNK + 1]
            if few:  # most cells are filled in a few pulses
                own = torch.nonzero((far > at[0][vessel]) & (near < at[-1][vessel]))[:, 0]
                n = torch.arange(i, i + len(at) - 1, device=a.device, dtype=torch.float64)
                held = torch.minimum(far[own], at[:, vessel[own]]).clamp_min(near[own]).diff(dim=0)
                excess[own] += (a[own] ** n[:, None] * held).sum(0)
                continue
            n = torch.arange(i, i + len(at) - 1, device=a.device, dtype=torch.float64)
            held = torch.minimum(far, at).clamp_min(near).diff(dim=0)
            excess += (a ** n[:, None] * held).sum(0)
        share = torch.where(fresh, excess / torch.where(fresh, far - near, 1.0), 0.0)
        return 1.0 + (1.0 - steady) / steady * share

    def _back_and_forth(
        self, some: Any, frame: int | Instant | None, tr_s: float, flip_rad: Any, t1_s: Any
    ) -> Any:
        """:meth:`enhancement` of the cells ``some`` of vessels whose flow reverses."""
        import torch

        rate, c = float(tr_s) / t1_s.double(), torch.cos(flip_rad.double())
        steady = -torch.expm1(-rate) / (1 - torch.exp(-rate) * c)
        (near, far), (ahead, all_) = self.travel_mm[:, some], self.onward_mm[:, some]
        length = torch.where(far.isfinite(), far - near, all_ - ahead)
        # Blood of a vessel that begins and ends inside never was outside.
        known = length.isfinite()
        part = (torch.arange(_PLACES, device=c.device, dtype=torch.float64) + 0.5) / _PLACES
        part = part[:, None] * torch.where(known, length, 0.0)
        behind, before = near + part, all_ - part  # (place, n): the way to either face
        slowest = max(float(rate.min()), 1e-9)
        count = math.ceil(-math.log(_LEFT) / slowest)
        drift, wide = self._drift and self._drift.ways(self, some, frame, tr_s, count), 1.0
        if drift is None:
            low = high = moved = self.moved_mm(frame, tr_s, count)
        else:
            faces = [torch.where(known, v.mean(0), 0.0) for v in (behind, before)]
            low, high = drift.bounds(float(torch.stack(faces).max()))
            wide = drift.widest
        # The least and the most that the axis had moved at any earlier pulse.
        least = np.minimum.accumulate(low[:, ::-1], axis=1)[:, ::-1]
        most = np.maximum.accumulate(high[:, ::-1], axis=1)[:, ::-1]
        vessel = self.vessel[some]
        on = lambda v: torch.as_tensor(v, device=c.device)[vessel]  # noqa: E731
        lost, seen = torch.zeros_like(behind), torch.zeros_like(behind)
        for i in range(1, count + 1, _CHUNK):
            rows = slice(i, i + _CHUNK)
            if drift is None:
                way = ahead = on(moved[:, rows]).T[:, None]  # (pulse, 1, n)
            else:
                way, ahead = drift(rows, faces[0])[:, None], drift(rows, -faces[1])[:, None]
            inside = (way <= behind) & (-ahead <= before)
            earlier = seen + inside.cumsum(0) - inside.long()
            j = torch.arange(i, i + len(way), device=c.device, dtype=torch.float64)[:, None, None]
            lost += (torch.exp(-j * rate) * (1 - c) * c**earlier * inside).sum(0)
            seen = seen + inside.sum(0)
            last = i + len(way) - 1
            gone = (on(least[:, last]) > wide * behind) | (-on(most[:, last]) > wide * before)
            left = torch.exp(-j[-1] * rate) * c.abs() ** seen
            if not bool(((left > _LEFT) & ~gone & known).any()):
                break
        return torch.where(known, (1 - lost).mean(0) / steady, 1.0)
