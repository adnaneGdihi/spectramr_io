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

Each streamline enters at its own place on the face. Assumed: pulses every TR, also between the heart phases of a gated scan; the whole slab excited
alike; the flip angle and T1 of a cell hold on its whole way; transverse magnetisation gone before
the next pulse; blood stays on its streamline (no mixing, no turbulence).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from spectramr_io.patient_motion import Heartbeat

__all__ = ["VolumeFlow", "mz_after", "stack_identity"]

#: What is left of the way to the steady state when the history of a cell is cut.
_LEFT = 1e-9
#: Pulses taken at once.
_CHUNK = 64


def mz_after(pulses: Any, *, flip_rad: float, tr_s: float, t1_s: float) -> Any:
    """The longitudinal magnetisation, of an equilibrium of 1, that a spoiled gradient echo finds
    after ``pulses`` earlier excitations."""
    e1 = math.exp(-tr_s / t1_s)
    steady = (1 - e1) / (1 - e1 * math.cos(flip_rad))
    return steady + (1 - steady) * (e1 * math.cos(flip_rad)) ** np.asarray(pulses, np.float64)


def stack_identity(layers: Any) -> dict:
    """Whose layers these are, at which heights and with which painted vessels, as the records of the
    maps tell; None where a record does not."""
    names = ("anatomy", "pathology", "seed", "body_size")
    painted = layers[0].record.get("vessel_paths", {})
    return {
        "vessels": {n: [p.points_mm.tolist(), p.radius_mm] for n, p in sorted(painted.items())},
        "patient": [layers[0].record.get(n) for n in names],
        "z_mm": [m.record.get("volume", {}).get("z_mm") for m in layers],
    }


@dataclass(frozen=True, eq=False)
class VolumeFlow:
    """``n`` moving cells of a stack of ``shape`` ``(layers, h, w)``: ``cells`` int64 ``(n,)`` their
    flat indices, ``unit`` float32 ``(3, n)`` their velocity along x, y and z over the speed on the
    axis of their ``vessel`` (int64 ``(n,)``), a row of ``waves_cm_s`` ``(vessel, frame)``, whose
    frames are spread evenly over a beat. Speeds must not be negative; the direction is in ``unit``.

    ``travel_mm`` float64 ``(2, n)`` is what the axis moves while blood comes from the face of the
    slab to the near and to the far end of the cell; infinite: blood that never was outside.

    With a ``heartbeat`` the history follows the beat; ``frame`` then is one phase of a gated scan,
    and with ``frame=None`` each readout takes the frame its excitation falls in. Without a
    ``heartbeat`` the flow is steady at ``frame``, or with ``frame=None`` at the mean over the beat."""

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

    def __post_init__(self) -> None:
        import torch

        waves = np.atleast_2d(np.asarray(self.waves_cm_s, dtype=np.float64))
        object.__setattr__(self, "waves_cm_s", waves)
        n = len(self.cells)
        want = {
            "cells": (torch.int64, (n,)), "unit": (torch.float32, (3, n)),
            "vessel": (torch.int64, (n,)), "travel_mm": (torch.float64, (2, n)),
        }  # fmt: skip
        for name, (dtype, shape) in want.items():
            v = getattr(self, name)
            if v.dtype != dtype or tuple(v.shape) != shape or v.device != self.cells.device:
                raise ValueError(f"VolumeFlow: {name} must be {dtype} {shape} on one device")
        if not (np.isfinite(waves).all() and (waves >= 0).all()):
            raise ValueError("VolumeFlow: a speed must be finite and not negative (no reversal)")
        if self.frame is not None and not 0 <= self.frame < self.frames:
            raise ValueError(f"frame must be in [0, {self.frames}), got {self.frame}")
        if not n:
            return
        near, far = self.travel_mm
        inside = (self.cells >= 0) & (self.cells < math.prod(self.shape))
        good = inside & self.unit.isfinite().all(0) & (near >= 0) & (far > near)
        good &= (self.vessel >= 0) & (self.vessel < len(waves))
        good |= near.isinf() & far.isinf() & inside
        if not bool(good.all()) or len(torch.unique(self.cells)) != n:
            raise ValueError("VolumeFlow: a cell is outside the stack, listed twice or malformed")

    @property
    def frames(self) -> int:
        return int(self.waves_cm_s.shape[1])

    def velocity(self, frame: int | None) -> Any:
        """``(3, n)`` float32 cm/s of ``frame``; None: the mean over the beat."""
        import torch

        w = self.waves_cm_s.mean(1) if frame is None else self.waves_cm_s[:, frame]
        w = torch.as_tensor(w, dtype=torch.float32, device=self.unit.device)
        return self.unit * w[self.vessel]

    def on_grid(self, frame: int | None) -> Any:
        """``(3, layers, h, w)`` float32 cm/s of ``frame``, 0 where nothing moves."""
        out = self.unit.new_zeros((3, math.prod(self.shape)))
        out[:, self.cells] = self.velocity(frame)
        return out.unflatten(1, self.shape)

    def moved_mm(self, frame: int | None, tr_s: float, pulses: int) -> np.ndarray:
        """``D_n`` ``(vessel, pulses + 1)``: how far each axis moved over the last ``n`` repetitions,
        at ``frame``."""
        back = np.arange(pulses + 1) * float(tr_s)
        if self.heartbeat is None or frame is None:
            w = self.waves_cm_s.mean(1) if frame is None else self.waves_cm_s[:, frame]
            return 10.0 * w[:, None] * back
        beat = self.heartbeat.rr_ms * 1e-3
        edges = np.arange(self.frames + 1) / self.frames * beat
        now = (frame + 0.5) / self.frames * beat
        out = []
        for w in self.waves_cm_s:
            total = np.concatenate([[0.0], np.cumsum(w) * beat / self.frames])
            at = lambda t: np.floor(t / beat) * total[-1] + np.interp(t % beat, edges, total)  # noqa: E731
            out.append(10.0 * (at(now) - at(now - back)))
        return np.maximum.accumulate(np.stack(out), axis=1)

    def enhancement(self, frame: int | None, *, tr_s: float, flip_rad: Any, t1_s: Any) -> Any:
        """``(n,)`` float64: the magnetisation the pulse finds in each cell over that of blood at
        rest. ``flip_rad`` and ``t1_s`` are ``(n,)``."""
        import torch

        e1 = torch.exp(-float(tr_s) / t1_s.double())
        a = torch.cos(flip_rad.double()) * e1
        steady = (1 - e1) / (1 - a)
        near, far = self.travel_mm
        fresh = far.isfinite()
        if not len(fresh):
            return a
        reach, most = torch.stack([torch.where(fresh, far, 0.0).max(), a.abs().max()]).tolist()
        count = max(1, math.ceil(math.log(_LEFT) / math.log(min(max(most, 1e-9), 1 - 1e-6))))
        moved = self.moved_mm(frame, tr_s, count)
        over = np.flatnonzero((moved >= reach).all(0))
        count = min(count, int(over[0])) if len(over) else count
        edges = torch.as_tensor(moved[:, : count + 1], device=a.device)[self.vessel].T
        excess = torch.zeros_like(a)
        for i in range(0, count, _CHUNK):
            at = edges[i : i + _CHUNK + 1]
            n = torch.arange(i, i + len(at) - 1, device=a.device, dtype=torch.float64)
            held = torch.minimum(far, at).clamp_min(near).diff(dim=0)
            excess += (a ** n[:, None] * held).sum(0)
        share = torch.where(fresh, excess / torch.where(fresh, far - near, 1.0), 0.0)
        return 1.0 + (1.0 - steady) / steady * share
