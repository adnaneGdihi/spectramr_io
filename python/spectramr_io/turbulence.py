r"""Turbulence behind a stenosis: how widely the velocity spreads in a cell, the signal lost by it, and the
pressure lost over the throat. SIMULATED.

**The signal.** ``M = int g(t) t dt`` (cycles s / m) is the first moment of the gradients from the excitation
to the sample (``flow_moments``): a spin of velocity ``v`` has the phase ``-2 pi v . M``. In a turbulent cell ``v``
is its mean plus a random part, here Gaussian with the standard deviation ``sigma`` along every axis,
without correlation between them, and constant from the excitation to the sample. The cell keeps its mean
phase and, of its signal, the share

.. math:: \langle e^{-2\pi i\,u\cdot M}\rangle = e^{-(2\pi)^2 \sigma^2 |M|^2 / 2}
          = \prod_{a} e^{-2\pi^2 \sigma^2 M_a^2}

(Dyverfeldt 2006, doi:10.1002/mrm.21022, whose ``k_v`` is ``2 pi M``). Eddies that turn over within the
encoding lose less signal; that is not modelled.

**The spread.** ``sigma`` is a share of the mean speed in the throat, the same for the jet and the slow blood
beside it. :data:`INTENSITY` is its root mean square over the six diameters behind the throat: the total
turbulent kinetic energy there, ``rho / 2`` times the sum of ``sigma^2`` over the axes, was 2.0e-5 and 9.4e-5 J
at 10 and 20 ml/s of water in a pipe of 14.6 mm with 75 % of its area closed (doi:10.1002/mrm.25698), which
is 0.13 and 0.14 of that speed. The energy was high between 3 and 6 diameters behind a throat, and it began
at a Reynolds number of 400 (doi:10.1371/journal.pone.0151540). ASSUMPTIONS: ``sigma^2`` goes as ``(x / 4)^2 exp(2 - x / 2)``
at ``x`` diameters behind the throat; the share holds for every narrowing and at each moment of the beat;
blood that runs back has no turbulence.

**The pressure.** The drop over the throat by the simplified Bernoulli equation, ``rho / 2 (v2^2 - v1^2)`` with
the speeds on the axis in the throat and before it: 4 mmHg per (m/s)^2.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

__all__ = [
    "Turbulence", "Wake", "add_spread", "axis_loss", "behind_stenoses", "pressure_drop_mmhg",
    "shape_behind", "spread_loss",
]  # fmt: skip

#: Root mean square of ``sigma`` over the six diameters behind a throat, over the mean speed in it.
INTENSITY = 0.13
#: Reynolds number of the open vessel below which there is no turbulence.
ONSET = 400.0
#: Kinematic viscosity (mm^2/s) and density (kg/m^3) of blood; ASSUMPTIONS within the usual range.
VISCOSITY, DENSITY = 3.3, 1060.0
#: Diameters behind the throat where ``sigma^2`` is highest, and where it is cut off.
_HIGH, _END = 4.0, 14.0


@dataclass(frozen=True)
class Turbulence:
    """``intensity`` is the root mean square of the velocity spread along one axis, over six diameters behind
    the throat, over the mean speed in the throat; ``onset`` the Reynolds number of the open vessel at which
    it begins."""

    intensity: float = INTENSITY
    onset: float = ONSET

    def __post_init__(self) -> None:
        if not 0 < self.intensity <= 1:
            raise ValueError(f"Turbulence intensity must be in (0, 1], got {self.intensity}")
        if not (math.isfinite(self.onset) and self.onset >= 0):
            raise ValueError(f"Turbulence onset must be a Reynolds number >= 0, got {self.onset}")


@dataclass(frozen=True, eq=False)
class Wake:
    """The lumen of a vessel with a stenosis: ``cells`` int64 ``(m,)`` and how far ``behind_mm`` the throat each
    lies along the vessel, whose open ``diameter_mm`` is narrowed by ``narrowing``. ``axis`` and ``mean`` are
    the speed on the axis and the mean speed of the open vessel over the speed that the waveform gives, which is
    ``wave_cm_s`` ``(frame,)`` or, without it, that of the vessel."""

    name: str
    cells: Any
    behind_mm: Any
    diameter_mm: float
    narrowing: float
    axis: float
    mean: float
    wave_cm_s: Any = None


def shape_behind(diameters: Any) -> Any:
    """``sigma`` at ``diameters`` behind the throat over its root mean square within six of them."""
    import torch

    def square(x: Any) -> Any:
        x = x / _HIGH
        inside = (x > 0) & (x < _END / _HIGH)
        return torch.where(inside, x**2 * torch.exp(2 - 2 * x), torch.zeros_like(x))

    grid = (torch.arange(6000, dtype=torch.float64) + 0.5) / 1000
    return (square(diameters) / float(square(grid).mean())).sqrt()


def axis_loss(sigma_m_s: Any, moment: Any) -> Any:
    """What a first moment ``moment`` ``(...)`` in cycles s / m along one axis leaves of the signal of cells with
    the velocity spread ``sigma_m_s`` ``(n,)``: ``(..., n)``. The loss of three axes is their product."""
    import torch

    return torch.exp(-2.0 * math.pi**2 * (moment[..., None] * sigma_m_s) ** 2)


def spread_loss(sigma_m_s: Any, moment: Sequence[float]) -> Any:
    """What the first moment ``moment`` ``(3,)`` leaves of the signal of cells with the spread ``sigma_m_s``."""
    import torch

    return torch.exp(-2.0 * math.pi**2 * sum(float(m) ** 2 for m in moment) * sigma_m_s**2)


def add_spread(flow: Any, wakes: Sequence[tuple[int, Wake]], turbulence: Turbulence) -> Any:
    """``flow`` (a ``volume_flow.VolumeFlow``) with the velocity spread of ``wakes``, each given with the number
    of its vessel. Blood at rest beside a jet joins the cells of the flow, with a speed of 0."""
    import torch

    device, many = flow.cells.device, math.prod(flow.shape)
    square = torch.zeros(many, dtype=torch.float64, device=device)
    owner = torch.full((many,), -1, dtype=torch.int64, device=device)
    owner[flow.cells] = flow.vessel
    onset = np.full(len(flow.waves_cm_s), math.inf)
    for vessel, wake in wakes:
        throat = wake.mean / (1.0 - wake.narrowing) ** 2
        sigma = turbulence.intensity * throat * shape_behind(wake.behind_mm / wake.diameter_mm)
        square[wake.cells] = torch.maximum(square[wake.cells], sigma**2)
        free = owner[wake.cells] < 0
        owner[wake.cells[free]] = vessel
        begins = turbulence.onset * VISCOSITY / wake.diameter_mm / wake.mean / 10.0
        onset[vessel] = min(onset[vessel], begins)
    beside = square > 0
    beside[flow.cells] = False
    more = beside.nonzero()[:, 0]
    cells = torch.cat([flow.cells, more])
    still = torch.full((2, len(more)), math.inf, dtype=torch.float64, device=device)
    return replace(
        flow, cells=cells, unit=torch.cat([flow.unit, flow.unit.new_zeros((3, len(more)))], 1),
        vessel=owner[cells], travel_mm=torch.cat([flow.travel_mm, still], 1),
        onward_mm=None if flow.onward_mm is None else torch.cat([flow.onward_mm, still], 1),
        spread=square[cells].sqrt().float(), onset_cm_s=np.where(np.isfinite(onset), onset, 0.0),
    )  # fmt: skip


def pressure_drop_mmhg(wake: Wake, waves_cm_s: np.ndarray) -> list[float]:
    """The drop over the throat of ``wake`` in every frame of the waveform ``waves_cm_s``, 0 where the blood runs
    back."""
    before = np.maximum(waves_cm_s, 0.0) * 1e-2 * wake.axis
    throat = before / (1.0 - wake.narrowing) ** 2
    return (DENSITY / 2 * (throat**2 - before**2) / 133.322).tolist()


def behind_stenoses(
    flow: Any, tubes: Sequence[Any], turbulence: Turbulence | None, who: str
) -> Any:
    """``flow`` with what follows from the stenoses of its ``tubes``: the pressure drops in its record and, if
    asked for, the ``turbulence``."""
    wakes = [(i, w) for i, tube in enumerate(tubes) for w in tube.wakes]
    if turbulence is not None and not isinstance(turbulence, Turbulence):
        raise TypeError(f"{who}: turbulence must be a Turbulence, got {type(turbulence).__name__}")
    if turbulence is not None and not wakes:
        raise ValueError(f"{who}: turbulence begins behind a stenosis, and there is none")
    if wakes:
        drops = {
            w.name: pressure_drop_mmhg(w, flow.waves_cm_s[i] if w.wave_cm_s is None else w.wave_cm_s)
            for i, w in wakes
        }
        flow.record["pressure_drop_mmhg"] = drops
    if turbulence is None:
        return flow
    flow.record["turbulence"] = {"intensity": turbulence.intensity, "onset": turbulence.onset}
    return add_spread(flow, wakes, turbulence)
