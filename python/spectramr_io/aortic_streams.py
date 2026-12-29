r"""Streams that the flow of a net without inertia lacks in the aorta: the jet of a narrow valve and the turn of the blood in the arch. SIMULATED.

Both are requests to ``vessel_separation.with_exchange`` and add no flow to any section.

**Valve.** :class:`ValveJet` lets the flow :math:`Q` through an opening of area ``opening_mm2``. A core of radius ``a(s)`` about ``e(s)``, from
:math:`\pi a^2` = the opening at the valve to the whole lumen after ``length_mm``, carries it, and the blood beside it is almost at rest.
With :math:`G = 1 - (\rho / a)^8` in the core, the added speed along the axis is :math:`U (G - \bar G)`; the speed across it closes the
balance in every section of a round tube, with an image of the core outside the wall. ``tilt`` lets the core run to one wall, as behind a valve
of two leaflets.

**Helix.** :class:`ArchHelix` adds :math:`c\,(1 - \rho^2/R^2)\; t \times \rho`, a turn about the axis, right-handed for a positive ``share``.

LIMITS: ``length_mm``, ``tilt`` and ``share`` are ASSUMPTIONS to be chosen and hold for the whole beat; no Reynolds number sets them. The history of the
excitation keeps the streamlines of the flow without them. A bend leaves a divergence of the order of the radius over that of the bend.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

__all__ = ["ArchHelix", "ValveJet", "helix", "through_valve"]

#: Half a step along the axis for the change of a section, mm.
_STEP = 0.05


@dataclass(frozen=True)
class ValveJet:
    """The jet of a valve at the start of ``part`` with an opening of ``opening_mm2``. ``tilt``, 0 to 1, is how far it goes to the wall at
    ``angle_deg`` about the axis from the outer curve (0: along the axis)."""

    part: str
    opening_mm2: float
    length_mm: float = 80.0
    tilt: float = 0.0
    angle_deg: float = 0.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.opening_mm2) and self.opening_mm2 > 0):
            raise ValueError(f"ValveJet: opening_mm2 must be positive, got {self.opening_mm2}")
        if not 20 <= self.length_mm <= 200 or not 0 <= self.tilt <= 1:
            raise ValueError(f"ValveJet: length_mm in [20, 200] and tilt in [0, 1], got {self}")


@dataclass(frozen=True)
class ArchHelix:
    """Blood that turns about the axis of ``part`` between two places along it; ``share`` is the fastest turn over the speed on the axis."""

    part: str
    from_mm: float
    to_mm: float
    share: float = 0.3

    def __post_init__(self) -> None:
        if not 0 <= self.from_mm < self.to_mm or not 0 < abs(self.share) <= 1:
            raise ValueError(f"ArchHelix: 0 <= from_mm < to_mm and share in [-1, 1], got {self}")


def _placed(flow: Any, path: Any, grid: tuple) -> tuple[Any, Any, Any, Any]:
    """``(own, s, off, t)`` of the moving cells: whether they lie in the tube ``path``, and where."""
    import torch

    from spectramr_io.vessel_path import near_path

    found, s, off, t = near_path(path, *grid)
    if not len(found):
        raise ValueError("aortic_streams: the vessel does not meet these layers")
    # ``near_path`` gives its cells in ascending order.
    spot = torch.searchsorted(found, flow.cells).clamp_max(len(found) - 1)
    return found[spot] == flow.cells, s[spot], off[:, spot], t[:, spot]


def _towards(path: Any, angle_deg: float, s: Any) -> Any:
    """``(3, n)``: across the axis at ``s``, at ``angle_deg`` from the outer curve."""
    import torch

    from spectramr_io.vessel_flap import across_axes

    line, _, to, _ = across_axes(path, 0.0, angle_deg)
    i = torch.searchsorted(torch.as_tensor(line, device=s.device), s).clamp_max(len(line) - 1)
    return torch.as_tensor(to, device=s.device)[i].T


def through_valve(flow: Any, net: Any, one: ValveJet, places: Any, grid: tuple) -> tuple[Any, Any]:
    """What ``one`` adds at the cells of ``flow``, over the speed of the reference part, and the cells it reaches."""
    import torch

    if one.part != net.reference or flow.record["profile"] != "plug":
        raise ValueError(
            f"ValveJet: the valve is at the start of the net, {net.reference!r}, and its flow has the profile 'plug'"
        )
    path = net.parts[one.part]
    first = math.sqrt(one.opening_mm2 / math.pi)
    if first >= path.radius_mm * path.scale_at(0.0):
        raise ValueError(f"ValveJet: an opening of {one.opening_mm2:g} mm2 is not narrower than the ring")
    own, s, off, t = _placed(flow, path, grid)
    to = _towards(path, one.angle_deg, s)

    def smooth(u: Any) -> Any:
        u = u.clamp(0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    def section(at: Any) -> tuple[Any, Any, Any, Any]:
        """Radius of the lumen, that of the core, how far the core lies aside, and its speed over the one beside it."""
        wide = path.radius_mm * torch.as_tensor(path.scale_at(at.cpu().numpy()), device=at.device)
        a = first + (wide - first) * smooth(at / one.length_mm)
        aside = one.tilt * (wide - a) * smooth(2.0 * at / one.length_mm)
        ratio = (wide / a) ** 2
        # With this the blood on the axis of the core has the speed Q / (pi a^2).
        faster = (path.radius_mm / wide) ** 2 * (ratio - 1.0) / (1.0 - 0.8 / ratio)
        return wide, a, aside, faster

    def within(rho: Any, a: Any) -> Any:
        """The integral of ``G r`` from 0 to ``rho``."""
        r = torch.minimum(rho, a)
        return r**2 / 2 - r**10 / (10 * a**8)

    wide, a, aside, faster = section(s)
    before, after = section(s - _STEP), section(s + _STEP)
    change = lambda f: (f(*after) - f(*before)) / (2 * _STEP)  # noqa: E731
    delta = off - aside * to
    rho = delta.norm(dim=0).clamp_min(1e-9)
    core = (1.0 - (rho / a) ** 8).clamp_min(0.0)
    forward = faster * (core - 0.8 * (a / wide) ** 2)
    # Across: the core widens, moves aside and is fed from beside it, with its image at R^2 / e.
    across = -change(lambda w, b, e, u: u * within(rho, b)) / rho**2 * delta
    across = across + faster * core * change(lambda w, b, e, u: e) * to
    lost = change(lambda w, b, e, u: u * 0.4 * b**2)
    image = off - wide**2 / aside.clamp_min(1e-6) * to
    across = across - lost * image / image.square().sum(0)
    across = across + 0.5 * change(lambda w, b, e, u: u * 0.8 * (b / w) ** 2) * off
    return forward * t + across, own & (s < one.length_mm)


def helix(flow: Any, net: Any, one: ArchHelix, places: Any, grid: tuple) -> tuple[Any, Any]:
    """As :func:`through_valve`, of an :class:`ArchHelix`."""
    import torch

    path = net.parts[one.part]
    own, s, off, t = _placed(flow, path, grid)
    wide = path.radius_mm * torch.as_tensor(path.scale_at(s.cpu().numpy()), device=s.device)
    u = (s - one.from_mm) / (one.to_mm - one.from_mm)
    held = own & (u > 0) & (u < 1)
    if not bool(held.any()):
        raise ValueError(f"ArchHelix: no moving cell of these layers lies there: {one}")
    axis = (flow.unit.double() * t).sum(0)[held].mean()
    r = off / wide
    # r (1 - r^2) is at most 2 / sqrt(27).
    size = one.share * axis * math.sqrt(27.0) / 2.0 * torch.sin(math.pi * u) ** 2
    turn = torch.linalg.cross(t, r, dim=0)
    return size * (1.0 - r.square().sum(0)).clamp_min(0.0) * turn, held
