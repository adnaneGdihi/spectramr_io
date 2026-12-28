r"""Where the spins of ``spin_engine`` are while a sequence plays: at rest, along the path of an object that moves, or
with the blood of a vessel. SIMULATED.

A spin that lies at ``r`` when pulse ``i`` acts lies at ``r + u(t)`` after it. The displacement is linear in the
**features** ``f`` of the spin, ``u_a(t) = W_a(t).f``: its place in the object for a path, its velocity for blood. So

.. math:: \int g\cdot u\,dt = \Big(\int g_a W_a\,dt\Big)\cdot f

is one row for a period and one for a sample, whatever the spins are.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import numpy as np

from spectramr_io.dispatch import exact_products

__all__ = ["Along", "Cells", "Conveyor", "Rest"]

_RASTER_S = 1e-5
#: The longest piece of a way over which a field is integrated by Simpson's rule, and the most pieces of a period.
_PIECE_S, _PIECES = 5e-3, 64


@dataclass(frozen=True)
class Cells:
    """What is read: the ``column`` of every cell, its density ``pd``, place ``xyz`` ``(cell, 3)`` m, the off-resonance
    ``hz`` that its magnetisation has had all the time and ``carried`` Hz or None, that which its spins carry in their
    phase and have during the readout, with the turns ``before`` that this misses of the time since the pulse, ``coils`` ``(coil, cell)``, T2' in s and ``spread`` ``(3, cell)`` Hz or None, and ``features``
    ``(cell, n)`` or None."""

    column: Any
    pd: Any
    xyz: Any
    hz: Any
    coils: Any
    t2_prime: Any = None
    spread: Any = None
    carried: Any = None
    before: Any = None
    features: Any = None


class Rest:
    """Spins that stay at ``z_m`` ``(spin,)`` from the centre of the slice with the transmit scale ``b1`` ``(spin,)``, and
    the cells that read them."""

    #: Indices of the spins that a spin follows into the slice, or None.
    upstream: Any = None

    def __init__(self, cells: Cells, z_m: Any, b1: Any) -> None:
        self._cells, self._z, self._b1 = cells, z_m, b1

    def cells(self, i: int, readout: int) -> Cells:
        """What ``readout`` after pulse ``i`` reads, as it lies when the pulse acts."""
        return self._cells

    def z_m(self, i: int) -> Any:
        """``(spin,)`` places along z when pulse ``i`` acts."""
        return self._z

    def b1(self, i: int) -> Any:
        """``(spin,)`` transmit scale at pulse ``i``."""
        return self._b1

    def hz(self, i: int) -> Any:
        """``(spin,)`` off-resonance during period ``i`` that is not in ``Cells.hz``, or None."""
        return None

    def fresh(self, i: int) -> Any:
        """``(spin,)`` bool: what came into the window since the pulse before ``i``, or None."""
        return None

    def moved(self, i: int) -> Any:
        """``((spin, 3) m, (spin,) turns)``: the way of period ``i`` and ``int g.u dt`` over it, or None."""
        return None

    def during(self, i: int, readout: int) -> Any:
        """``(sample, n)``: ``int g_a W_a dt`` from pulse ``i`` to every sample, or None."""
        return None


class Conveyor(Rest):
    """Blood of the velocities ``v`` ``(period, spin, 3)`` m/s. The spins of a column lie evenly over a window of
    ``length_m`` ``(spin,)`` about ``middle_m``; one that leaves it comes in at the other end with what ``upstream`` holds.
    ``periods`` and ``readouts`` are those of ``sequence_periods``."""

    def __init__(
        self, cells: Cells, z_m: Any, b1: Any, v: Any, *, middle_m: Any, length_m: Any,
        periods: list[dict], readouts: list[dict], upstream: Any, speed: Callable[[int], Any],
    ) -> None:  # fmt: skip
        super().__init__(cells, z_m, b1)
        self.v, self.upstream, self.periods, self.readouts = v, upstream, periods, readouts
        self.speed = speed
        low, stays = middle_m - 0.5 * length_m, length_m <= 0
        length = length_m.masked_fill(stays, 1.0)
        self.place, self.new, turn, way = [], [None], None, z_m * 0
        for i, p in enumerate(periods):
            now = (way + z_m - low) / length
            lap = now.floor()
            if i:
                self.new.append((lap != turn) & ~stays)
            turn = lap
            here = low + (now - lap) * length
            # Far upstream: beyond every slice.
            self.place.append(here.masked_fill(stays, float("inf")))
            way = way + v[i][:, 2] * p["dt_s"]

    def cells(self, i: int, readout: int) -> Cells:
        return replace(self._cells, features=self.speed(i))

    def z_m(self, i: int) -> Any:
        return self.place[i]

    def fresh(self, i: int) -> Any:
        return self.new[i]

    def moved(self, i: int) -> Any:
        import torch

        p, v = self.periods[i], self.v[i]
        row = v.new_tensor(np.asarray(p["q"]) * p["dt_s"] - np.asarray(p["m1"]))
        with exact_products(v):
            swept = torch.mv(v, row)
        return v * p["dt_s"], swept

    def during(self, i: int, readout: int) -> Any:
        r = self.readouts[readout]
        q, t = np.asarray(r["q"]), np.asarray(r["t_s"])
        area = np.zeros_like(q)
        area[1:] = np.cumsum(0.5 * (q[1:] + q[:-1]) * np.diff(t)[:, None], 0)
        return q * t[:, None] - (area - area[len(t) // 2] + np.asarray(r["m1"]))


class Along(Rest):
    """The spins of an object on a ``MotionPath``. ``origin`` ``(spin, 3)`` m is where each lies in the object and
    ``cells.features`` ``(cell, 4)`` that of each cell with a 1. ``view`` gives the fields and coils of a pose
    (``spin_path``)."""

    def __init__(
        self, cells: Cells, origin: Any, b1: Any, *, seq: Any, path: Any, starts: list[float],
        periods: list[dict], readouts: list[dict], centre_m: float, view: Any,
    ) -> None:  # fmt: skip
        import torch

        super().__init__(cells, origin[:, 2] - centre_m, b1)
        self.seq, self.path, self.starts, self.periods = seq, path, starts, periods
        self.readouts, self.centre, self.view = readouts, centre_m, view
        self.features = torch.cat((origin, torch.ones_like(origin[:, :1])), 1)
        ends = [*starts, starts[-1] + periods[-1]["dt_s"]]
        self.turn, shift = path.at(ends)
        self.shift = shift * 1e-3
        self._swept: tuple[int, Any] = (-1, None)

    def _at(self, i: int) -> np.ndarray:
        """``(3, 4)`` of the pose at pulse ``i``."""
        return np.concatenate([self.turn[i], self.shift[i][:, None]], 1)

    def _placed(self, matrix: np.ndarray) -> Any:
        f = self.features
        with exact_products(f):
            return f @ f.new_tensor(matrix).mT

    def z_m(self, i: int) -> Any:
        return self._placed(self._at(i))[:, 2] - self.centre

    def b1(self, i: int) -> Any:
        found = self.view.spins("b1", self.turn[i], self.shift[i])
        return self._b1 if found is None else found

    def _mean(self, field: Callable, begin: float, end: float) -> Any:
        """The mean of ``field(R, d)`` along the way from ``begin`` to ``end`` s, or None."""
        n = 2 * min(_PIECES, max(1, math.ceil((end - begin) / _PIECE_S)))
        turn, shift = self.path.at(np.linspace(begin, end, n + 1))
        total = field(turn[0], shift[0] * 1e-3)
        if total is None:
            return None
        for k in range(1, n + 1):
            share = 1.0 if k == n else 4.0 if k % 2 else 2.0
            total = total + share * field(turn[k], shift[k] * 1e-3)
        return total / (3.0 * n)

    def hz(self, i: int) -> Any:
        begin = self.starts[i]
        return self._mean(partial(self.view.spins, "b0"), begin, begin + self.periods[i]["dt_s"])

    def cells(self, i: int, readout: int) -> Cells:
        """The coils and the field are those of the middle of the readout, and the field before it counts by its mean."""
        t = self.readouts[readout]["t_s"]
        middle, begin = float(t[len(t) // 2]), self.starts[i]
        (turn,), (shift,) = self.path.at([begin + middle])
        off, before = self.view.cells(turn, shift * 1e-3), None
        if off is not None:
            before = middle * (self._mean(self.view.cells, begin, begin + middle) - off)
        return replace(
            self._cells, xyz=self.view.places(self.turn[i], self.shift[i]), coils=self.view.coils(turn, shift * 1e-3),
            carried=off, before=before,
        )  # fmt: skip

    def _sweep(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """``(edges s, int g_a W_a dt (edge, 4))`` over period ``i``."""
        if self._swept[0] != i:
            last = self.periods[i]["dt_s"]
            inside = [r["t_s"][-1] for r in self.readouts if r["period"] == i]
            n = max(1, int(np.ceil(max([last, *inside]) / _RASTER_S - 1e-6)))
            edges = np.arange(n + 1) * _RASTER_S
            middle = edges[:-1] + 0.5 * _RASTER_S
            g = np.asarray(self.seq.native.gradients(self.starts[i] + middle[0], _RASTER_S, n))
            turn, shift = self.path.at(self.starts[i] + middle)
            way = np.concatenate([turn, shift[..., None] * 1e-3], 2) - self._at(i)
            rows = np.einsum("ta,tab->tb", g, way) * _RASTER_S
            self._swept = i, (edges, np.concatenate([np.zeros((1, 4)), np.cumsum(rows, 0)]))
        return self._swept[1]

    def during(self, i: int, readout: int) -> Any:
        edges, rows = self._sweep(i)
        t = self.readouts[readout]["t_s"]
        return np.stack([np.interp(t, edges, row) for row in rows.T], 1)

    def moved(self, i: int) -> Any:
        import torch

        edges, rows = self._sweep(i)
        row = np.array([np.interp(self.periods[i]["dt_s"], edges, r) for r in rows.T])
        with exact_products(self.features):
            swept = torch.mv(self.features, self.features.new_tensor(row))
        return self._placed(self._at(i + 1) - self._at(i)), swept
