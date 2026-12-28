r"""Blood that separates from the outer wall behind a fork, and a jet through the neck of an aneurysm. SIMULATED.

The flow of a net has no inertia. A real stream keeps to the flow divider, so behind a fork it is fast there and slow, or turned round, at the
outer wall. :func:`with_exchange` adds that as a reduced model, the curl of a stream function in a tube of radius ``R``,

.. math:: v = \nabla\psi \times b, \quad \psi = U\, h(s)\, (1 - \rho^2/R^2)^2, \quad h = \sin^2(\pi s / L),

with ``b`` across the tube. Its axial part is ``-4 U h q / R^2 (1 - \rho^2 / R^2)`` at the place ``q`` towards one side: odd, so it carries nothing
through any section, and the flow of every artery stays as it was. It has no divergence in a straight tube and is 0 at the wall.
On a parabola of ``u_0`` on the axis the sum is ``u_0 (1 - \rho^2/R^2) (1 - c h q/R)``, which turns round at the outer wall
where ``strength c > 1``.

LIMITS: ``c`` and ``L`` are ASSUMPTIONS to be chosen: no Reynolds number, pressure or viscosity sets them, and they hold for the whole beat. In a bent tube a
divergence of the order of its radius over that of the bend is left. The history of the excitation keeps the streamlines of the flow
without it. Wall shear stress must not be read from it; for that bring a solved field with ``flow_import``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

__all__ = ["NeckJet", "Separation", "with_exchange"]


@dataclass(frozen=True)
class Separation:
    """Blood slowed at the outer wall of ``part`` of a net behind its fork from ``parent``: ``strength`` 0 to 2, above 1 with blood that turns
    round, over ``length_radii`` radii, 2 to 20 (assumed ranges)."""

    part: str
    parent: str
    strength: float = 1.3
    length_radii: float = 6.0

    def __post_init__(self) -> None:
        if not 0 < self.strength <= 2:
            raise ValueError(f"Separation: strength must be in (0, 2], got {self.strength}")
        if not 2 <= self.length_radii <= 20:
            raise ValueError(
                f"Separation: length_radii must be in [2, 20], got {self.length_radii}"
            )


@dataclass(frozen=True)
class NeckJet:
    """Blood that enters the sac on ``part`` along the far side of the neck and leaves along the near one. ``share``, 0 to 1, is its largest
    speed over that on the axis of the reference artery of the net (assumption)."""

    part: str
    share: float = 0.3

    def __post_init__(self) -> None:
        if not 0 < self.share <= 1:
            raise ValueError(f"NeckJet: share must be in (0, 1], got {self.share}")


def _exchange(q: Any, rho2: Any, s: Any, length: float, radius: float) -> tuple[Any, Any]:
    """The speed along the axis and towards ``q`` for the largest slope ``U = R / 4``; 0 outside the tube."""
    import torch

    h = torch.sin(math.pi * s / length) ** 2
    slope = math.pi / length * torch.sin(2 * math.pi * s / length)
    inside = (s > 0) & (s < length) & (rho2 < radius**2)
    left = 1.0 - rho2 / radius**2
    return -q / radius * left * h * inside, -radius / 4 * left**2 * slope * inside


def _unit(v: np.ndarray, why: str) -> np.ndarray:
    size = float(np.linalg.norm(v))
    if size < 0.05:
        raise ValueError(why)
    return v / size


def _behind_fork(flow: Any, net: Any, one: Separation, places: Any, grid: tuple) -> tuple[Any, Any]:
    import torch

    from spectramr_io.vessel_path import near_path

    path, parent = net.parts[one.part], net.parts[one.parent]
    length, line, way = path.dense(0.1)
    _, trunk, along = parent.dense(0.1)
    gaps = [float(np.linalg.norm(trunk - end, axis=1).min()) for end in (line[0], line[-1])]
    if min(gaps) > parent.radius_mm:
        raise ValueError(f"Separation: {one.part!r} does not begin or end in {one.parent!r}")
    last = gaps[1] < gaps[0]
    end, sign = (line[-1], -1.0) if last else (line[0], 1.0)
    away = sign * (way[-1] if last else way[0])
    at = int(np.linalg.norm(trunk - end, axis=1).argmin())
    # The stream goes on as in the parent, to the wall of the flow divider.
    outer = -_unit(
        along[at] - np.dot(along[at], away) * away,
        f"Separation: {one.part!r} goes straight on from {one.parent!r} and has no outer wall",
    )
    found, s, off, t = near_path(path, *grid)
    nothing = f"Separation: no moving cell of these layers lies behind the fork of {one.part!r}"
    if not len(found):
        raise ValueError(nothing)
    order = found.argsort()
    spot = torch.searchsorted(found[order], flow.cells).clamp_max(len(found) - 1)
    own = found[order][spot] == flow.cells
    # Away from the fork, along ``t``.
    s, off, t = s[order][spot], off[:, order][:, spot], sign * t[:, order][:, spot]
    s = (float(length[-1]) - s if last else s) - parent.radius_mm
    side = torch.as_tensor(outer, device=off.device, dtype=off.dtype)[:, None]
    side = side - (side * t).sum(0) * t
    side = side / side.norm(dim=0).clamp_min(1e-9)
    reach = one.length_radii * path.radius_mm
    far = own & (s > 0) & (s < reach)
    if not bool(far.any()):
        raise ValueError(nothing)
    # The mean of a parabola is half of its axis.
    axis = 2.0 * (flow.unit.double() * t).sum(0)[far].mean()
    forward, across = _exchange((off * side).sum(0), off.square().sum(0), s, reach, path.radius_mm)
    return one.strength * axis * (forward * t + across * side), far


def _through_neck(flow: Any, net: Any, one: NeckJet, places: Any, grid: tuple) -> tuple[Any, Any]:
    import torch

    if f"{one.part}_sac" not in net.parts:
        raise ValueError(
            f"NeckJet: {one.part!r} has no aneurysm; add one with vessel_disease.with_aneurysm"
        )
    sac, neck, parent = (net.parts[n] for n in (f"{one.part}_sac", f"{one.part}_neck", one.part))
    on = lambda v: torch.as_tensor(np.array(v), device=places.device, dtype=places.dtype)[:, None]  # noqa: E731
    ends, (_, trunk, along) = sac.points_mm, parent.dense(0.1)
    centre, way = ends.mean(0), _unit(ends[-1] - ends[0], "NeckJet: the sac has no direction")
    tangent = along[int(np.linalg.norm(trunk - centre, axis=1).argmin())]
    side = _unit(tangent - np.dot(tangent, way) * way, "NeckJet: the sac lies along its artery")
    # Half in the artery and half in the sac, with the neck in the middle.
    half = min(sac.radius_mm, 2.0 * parent.radius_mm)
    mouth = centre - way * math.sqrt(sac.radius_mm**2 - neck.radius_mm**2)
    at = places - on(mouth - half * way)
    s, q = (at * on(way)).sum(0), (at * on(side)).sum(0)
    rho2 = (at - s * on(way)).square().sum(0)
    forward, across = _exchange(q, rho2, s, 2 * half, neck.radius_mm)
    held = (s > 0) & (s < 2 * half) & (rho2 < neck.radius_mm**2)
    # q (1 - q^2) is at most 2 / sqrt(27); blood goes into the sac on the far side.
    size = -one.share * math.sqrt(27.0) / 2.0
    return size * (forward * on(way) + across * on(side)), held


#: What a request adds, ``(flow, net, request, places, grid)``.
_KINDS: dict[type, Callable[..., tuple[Any, Any]]] = {
    Separation: _behind_fork,
    NeckJet: _through_neck,
}


def with_exchange(flow: Any, layers: Sequence[Any], net: Any, one: Separation | NeckJet) -> Any:
    """``flow`` (a ``volume_flow.VolumeFlow`` of ``layers`` with the vessels of ``net``) with ``one`` added. Every section keeps its
    volume flow."""
    import torch

    from spectramr_io.vessel_flow import _positions
    from spectramr_io.vessel_volume import _cell, _heights

    if type(one) not in _KINDS:
        raise TypeError(f"with_exchange: needs a Separation or a NeckJet, got {one!r}")
    names = {one.part, getattr(one, "parent", one.part)}
    if missing := sorted(names - set(net.parts)):
        raise ValueError(f"with_exchange: no part {missing}; the net has {sorted(net.parts)}")
    y, x = _positions(layers[0])
    z = _heights(layers)
    layer, flat = flow.cells // y.numel(), flow.cells % y.numel()
    heights = torch.as_tensor(z, device=y.device, dtype=torch.float64)
    places = torch.stack([x.flatten()[flat].double(), y.flatten()[flat].double(), heights[layer]])
    more, held = _KINDS[type(one)](flow, net, one, places, (y, x, z, _cell(layers[0])))
    if not bool(held.any()):
        raise ValueError(f"with_exchange: no moving cell of these layers is reached by {one}")
    note = {
        "kind": type(one).__name__,
        **asdict(one),
        "cells": int(held.sum()),
        "status": "assumption",
    }
    listed = [*flow.record.get("exchange", []), note]
    return replace(
        flow, unit=flow.unit + (more * held).float(), record={**flow.record, "exchange": listed}
    )
