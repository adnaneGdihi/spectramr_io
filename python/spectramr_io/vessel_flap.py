r"""A flap that parts the lumen of a vessel in two, as in a dissection of the aorta. SIMULATED.

The flap is a sheet across the vessel at the distance ``h(s)`` from its axis towards the false lumen, flat in every section. It lies on
the wall where it begins and ends, reaches its place within ``ramp_radii`` radii, and may turn about the axis on its way. Blood
passes it only through ``tears``. ``vessel_net`` leaves the cells of the sheet out of the lumen and lets no flow through a face between its sides,
so both lumens share the flow as their resistances and the tears make them. The sheet does not move with the beat.

With ``u`` the flow whose tears cost pressure and ``u_0`` that whose tears cost none, both with the same ends, ``w = swing (u_0 - u)`` carries
nothing through a whole section. The blood moves as ``u p(t) + w (p(t) - mean p)``: at systole the wide lumen takes more than its mean share, and between
the beats blood runs back in it and on in the other one (``vessel_waves``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

__all__ = ["Flap", "Sides", "across_axes", "offset_of_share", "sides"]


@dataclass(frozen=True)
class Flap:
    """``part`` is parted between the places ``from_mm`` and ``to_mm`` along it, with ``false_share`` of the section in the false lumen. That
    lies at ``angle_deg`` about the axis from the outer curve of the vessel, and ``turn_deg`` further where the flap ends. ``tears``
    are ``(place, length)`` in mm along the part, as wide as they are long; none: a false lumen without flow. ``tear_loss_mm`` is the
    length of open lumen that costs as much pressure as a passage through a tear: the loss of its jet, which a flow without inertia lacks. ``swing``, 0 to 1, is how much the shares
    of the two lumens change over the beat; it needs a ``tear_loss_mm`` and is one for all flaps of a net."""

    part: str
    from_mm: float
    to_mm: float
    false_share: float = 0.6
    angle_deg: float = 0.0
    turn_deg: float = 0.0
    thickness_mm: float = 2.0
    tears: tuple[tuple[float, float], ...] = ()
    ramp_radii: float = 1.5
    tear_loss_mm: float = 0.0
    swing: float = 0.0

    def __post_init__(self) -> None:
        if not 0 <= self.from_mm < self.to_mm:
            raise ValueError(f"Flap: needs 0 <= from_mm < to_mm, got {self.from_mm}, {self.to_mm}")
        if not 0.1 <= self.false_share <= 0.9:
            raise ValueError(f"Flap: false_share must be in [0.1, 0.9], got {self.false_share}")
        if not self.thickness_mm > 0 or not self.ramp_radii > 0:
            raise ValueError("Flap: thickness_mm and ramp_radii must be positive")
        if not 0 <= self.tear_loss_mm < math.inf:
            raise ValueError(f"Flap: tear_loss_mm must be 0 or more, got {self.tear_loss_mm}")
        if not 0 <= self.swing <= 1 or (self.swing and not (self.tear_loss_mm and self.tears)):
            raise ValueError(f"Flap: swing in [0, 1] with tears that cost pressure, got {self}")
        for place, length in self.tears:
            if not self.from_mm < place < self.to_mm or not length > 0:
                raise ValueError(
                    f"Flap: a tear lies between from_mm and to_mm, got {(place, length)}"
                )


@dataclass(frozen=True, eq=False)
class Sides:
    """Of ``n`` cells: ``side`` 0 where there is no flap, 1 in the true and 2 in the false lumen, ``far_mm`` the distance from the
    sheet, ``sheet`` the cells in it, ``open`` those in a tear and ``loss_mm`` the ``Flap.tear_loss_mm`` of each."""

    side: Any
    far_mm: Any
    sheet: Any
    open: Any
    loss_mm: Any

    def of(self, index: Any) -> Sides:
        return Sides(*(v[index] for v in (self.side, self.far_mm, self.sheet, self.open, self.loss_mm)))

    def apart(self, next_: Any, part: Any) -> Any:
        """The faces ``(3, 2, n)`` that the sheet closes: between the lumens but for the tears, and the ends of the false one along its
        own ``part``. A branch leaves from the lumen that holds more of its mouth, or it would join the two."""
        import torch

        a, b, other = self.side.expand_as(next_), self.side[next_], part[next_]
        ends = (a * b == 0) & ((a == 2) != (b == 2)) & (part == other)
        mouth = (next_ >= 0) & (part != other) & ((a == 0) != (b == 0))
        branch = torch.where(a == 0, part.expand_as(next_), other)
        lumen = torch.maximum(a, b)
        count = torch.bincount((branch * 3 + lumen)[mouth], minlength=3 * (int(part.max()) + 1))
        main = count.view(-1, 3).argmax(1)
        return ((a * b == 2) & ~(self.open & self.open[next_])) | ends | (mouth & (lumen != main[branch]))

    def eased(self, next_: Any, size: Any) -> Any:
        """The factor ``(3, 2, n)`` on the conductance between cells of ``size`` ``(3,)`` mm: below 1 where one side meets the other."""
        step = size[:, None, None]
        return (step / (step + self.loss_mm)).masked_fill(self.side * self.side[next_] != 2, 1.0)

    def slowed(self, k: Any, radius: Any) -> Any:
        """The conductance ``k`` of a round section with a wall at the sheet too."""
        beside = (2 * radius * self.far_mm).clamp_min(1e-3 * radius**2)
        return (k**-2 + beside**-2) ** -0.5


def offset_of_share(share: float) -> float:
    """The distance of a chord from the middle, over the radius, that cuts ``share`` off a circle."""
    h = np.linspace(-1.0, 1.0, 4001)
    cut = (np.arccos(h) - h * np.sqrt(1 - h**2)) / math.pi
    return float(np.interp(share, cut[::-1], h[::-1]))


def across_axes(
    path: Any, from_mm: float, angle_deg: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(s, points, towards, beside)`` along ``path``: unit vectors across it, carried along without a turn, at ``angle_deg(s)`` (or one number)
    from the outer curve at the place ``from_mm``."""
    from spectramr_io.vessel_path import _frame

    s, at, tangent = path.dense(0.5)
    first, second = _frame(tangent)
    i = int(np.abs(s - from_mm).argmin())
    outer = at[i] - at.mean(0)
    zero = math.atan2(float((outer * second[i]).sum()), float((outer * first[i]).sum()))
    turn = angle_deg(s) if callable(angle_deg) else np.full(len(s), angle_deg)
    a = (zero + np.radians(turn))[:, None]
    return s, at, np.cos(a) * first + np.sin(a) * second, np.cos(a) * second - np.sin(a) * first


def sides(net: Any, points: Any, part: Any, along_mm: Any) -> Sides:
    """The :class:`Sides` of ``points`` ``(n, 3)`` in mm that lie on ``part`` at ``along_mm``, by the flaps of ``net``."""
    import torch

    none = torch.zeros_like(part)
    out = Sides(none, torch.full_like(along_mm, math.inf), none > 0, none > 0, torch.zeros_like(along_mm))
    for flap in net.flaps:
        path = net.parts[flap.part]
        long = flap.to_mm - flap.from_mm
        turn = lambda v, f=flap, d=long: f.angle_deg + f.turn_deg * np.clip((v - f.from_mm) / d, 0, 1)  # noqa: E731
        s, at, to, across = across_axes(path, flap.from_mm, turn)
        if flap.to_mm > s[-1]:
            raise ValueError(f"Flap: {flap.part!r} is {s[-1]:.0f} mm long, to_mm is {flap.to_mm}")
        own = (part == list(net.parts).index(flap.part)).nonzero()[:, 0]
        on = lambda v: torch.as_tensor(np.array(v), device=points.device, dtype=points.dtype)  # noqa: E731
        place = along_mm[own]
        i = torch.searchsorted(on(s), place).clamp_max(len(s) - 1)
        off = points[own] - on(at)[i]
        wide = on(path.radius_mm * path.scale_at(s))[i]
        ramp = flap.ramp_radii * wide
        near = torch.minimum(place - flap.from_mm, flap.to_mm - place)
        rise = torch.sin(math.pi / 2 * (near / ramp).clamp(0.0, 1.0))
        h = wide * (1.0 - (1.0 - offset_of_share(flap.false_share)) * rise)
        g = (off * on(to)[i]).sum(1) - h
        aside = (off * on(across)[i]).sum(1)
        held = near > 0
        torn, edge = torch.zeros_like(held), torch.zeros_like(g)
        for centre, length in flap.tears:
            left = length / 2 - torch.maximum((place - centre).abs(), aside.abs())
            torn |= left > 0
            edge = torch.maximum(edge, left)
        edge = torch.maximum(edge.clamp_min(0.0), (-near).clamp_min(0.0))
        far = torch.hypot((g.abs() - flap.thickness_mm / 2).clamp_min(0.0), edge)
        side = torch.where(held, torch.where(g > 0, 2, 1), 0)
        sheet = held & ~torn & (g.abs() < flap.thickness_mm / 2)
        out = replace(
            out, side=out.side.index_put((own,), side), far_mm=out.far_mm.index_put((own,), far),
            sheet=out.sheet.index_put((own,), sheet), open=out.open.index_put((own,), torn),
            loss_mm=out.loss_mm.index_put((own,), torch.full_like(g, flap.tear_loss_mm)),
        )  # fmt: skip
    return out
