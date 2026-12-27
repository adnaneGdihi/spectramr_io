r"""The way of blood through an artery whose wall moves, for its excitation history. SIMULATED.

Blood keeps its share of the radius. With ``A(t)`` the area of the lumen over the drawn one, ``u`` the speed on the
axis of the waveform and ``x`` the way of the blood in mm of the axis, counted from where the waveform holds,

.. math:: \dot x = (u - \sigma \dot A\, x) / A , \qquad
          x(t)\, A(t)^\sigma = \int u\, A^{\sigma - 1} dt :

the wall takes up ``dA/dt`` on the way and the flow falls by it. ``sigma`` is twice the parabola of the blood,
1 for a plug. The powers between 0 and 2 come from the parabola through ``A^0``, ``A^1`` and ``A^2``. In a net ``sigma`` and the offset are
those at the cell, on its whole way (ASSUMPTION).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["Drift", "Ways"]


@dataclass(frozen=True, eq=False)
class Drift:
    """What the history of ``n`` cells between moving walls needs: the ``wall``, ``sigma`` ``(n,)`` and ``stored``
    ``(n,)``, cm/s on the axis for a growth of 1/s."""

    wall: Any
    sigma: Any
    stored: Any

    def ways(self, flow: Any, some: Any, frame: Any, tr_s: float, pulses: int) -> Ways:
        """The :class:`Ways` of the cells ``some`` of ``flow`` over the last ``pulses`` repetitions."""
        import torch

        wall, back = self.wall, np.arange(pulses + 1) * float(tr_s)
        of_beats = wall.beats is not None
        moved = np.stack([
            flow.moved_mm(
                frame, tr_s, pulses,
                (wall.area ** (k - 1.0), wall.beats[0] ** (k - 1.0) if of_beats else None),
            )
            for k in range(3)
        ])  # fmt: skip
        area = wall.area_back(frame, back)
        on = lambda v: torch.as_tensor(v, device=self.sigma.device)  # noqa: E731
        return Ways(
            moved, area, on(moved), on(area), flow.vessel[some], self.sigma[some], self.stored[some]
        )


@dataclass(frozen=True, eq=False)
class Ways:
    """``rows`` ``(3, vessel, pulses + 1)``: the ways ``int u A^(k-1) dt`` and ``areas`` ``(vessel, pulses + 1)`` that lie each
    number of pulses back, on the CPU and, ``moved`` and ``area``, on the device of the cells."""

    rows: np.ndarray
    areas: np.ndarray
    moved: Any
    area: Any
    vessel: Any
    sigma: Any
    stored: Any

    def __call__(self, pulses: slice, place_mm: Any) -> Any:
        """``(pulse, n)`` how far blood that saw them came, up to a face ``place_mm`` behind it (negative: ahead):
        it lies on this side of that face at a pulse if its way to it is longer than this."""
        s = self.sigma
        none, one, two = (row[:, pulses][self.vessel].T for row in self.moved)
        area, now = self.area[:, pulses][self.vessel].T, self.area[:, 0][self.vessel]
        grown = (2 - s) * (area - now) + (s - 1) / 2 * (area.square() - now.square())
        way = none + s * (2 - s) * (one - none) + s * (s - 1) / 2 * (two - none)
        return (way - grown * (10.0 * self.stored + s * place_mm)) / now**s

    def bounds(self, reach_mm: float) -> tuple[np.ndarray, np.ndarray]:
        """``(vessel, pulses + 1)`` that no :meth:`__call__` times ``A^sigma`` of a face within ``reach_mm`` is below,
        and above."""
        low, high = self.rows.min(0), self.rows.max(0)
        most = float(self.stored.abs().max()) if len(self.stored) else 0.0
        slack = (self.areas.max() ** 2 - 1.0) * (10.0 * most + 2.0 * reach_mm)
        slack = slack + (high - low) / 4.0
        return low - slack, high + slack

    @property
    def widest(self) -> float:
        """The most by which :meth:`__call__` is divided."""
        return float(self.areas[:, 0].max()) ** 2
