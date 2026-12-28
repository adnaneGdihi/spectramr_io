r"""Blood that circles in an aneurysm. SIMULATED.

The flow of a net (``net_volume``) has no inertia: it takes the easiest way, and a sac stays almost at rest. Blood with inertia crosses the neck and
turns round in the sac. :func:`with_sac_vortex` adds that turn as a reduced model,

.. math:: v = c\,(1 - r^2/R^2)\; n \times r ,

inside the ball of the sac, of centre 0 and radius ``R``, about the axis ``n`` across the parent artery and the neck. It has no divergence, is 0 at the
wall and runs along every sphere, so nothing enters or leaves the ball and the volume flow of every
artery stays as it was. Its largest speed is ``share`` of that on the axis of the reference artery and follows the waveform.

LIMITS: the size is an ASSUMPTION to be chosen; no pressure or viscosity drives it; the jet at the neck, the separation behind a
fork and the wall shear stress are not in it. For those bring the field of a flow solver with ``flow_import``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

__all__ = ["SacVortex", "with_sac_vortex"]

#: ``r (1 - r^2)`` is at most this.
_MOST = 2.0 / math.sqrt(27.0)


@dataclass(frozen=True)
class SacVortex:
    """The turn in the sac on ``part`` of a net (``vessel_disease.with_aneurysm``): ``share`` is its largest speed over that
    on the axis of the net's reference artery, positive if blood at the neck goes on as in the artery."""

    part: str
    share: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.share) and 0 < abs(self.share) <= 1):
            raise ValueError(f"SacVortex: share must be in [-1, 1] and not 0, got {self.share}")


def with_sac_vortex(flow: Any, layers: Sequence[Any], net: Any, vortex: SacVortex) -> Any:
    """``flow`` (a ``volume_flow.VolumeFlow`` of ``layers`` with the vessels of ``net``) with ``vortex`` in the sac."""
    import torch

    from spectramr_io.vessel_flow import _positions
    from spectramr_io.vessel_volume import _heights

    name = f"{vortex.part}_sac"
    if name not in net.parts:
        raise ValueError(
            f"with_sac_vortex: {vortex.part!r} has no aneurysm; add one with vessel_disease.with_aneurysm"
        )
    device = flow.cells.device
    sac, parent = net.parts[name], net.parts[vortex.part]
    on = lambda v: torch.as_tensor(v, dtype=torch.float64, device=device)  # noqa: E731
    ends = on(sac.points_mm)
    centre, way = ends.mean(0), ends[-1] - ends[0]
    _, axis, tangent = (on(v) for v in parent.dense(0.1))
    along = tangent[(axis - centre).norm(dim=1).argmin()]
    # At the neck, on the side of -way, the blood goes along the artery.
    turn = torch.linalg.cross(along, way / way.norm(), dim=0)
    turn = turn / turn.norm()
    y, x = _positions(layers[0])
    layer, flat = flow.cells // y.numel(), flow.cells % y.numel()
    z = on(_heights(layers))[layer]
    at = torch.stack([x.flatten()[flat].double(), y.flatten()[flat].double(), z]) - centre[:, None]
    r = at.norm(dim=0) / sac.radius_mm
    held = r < 1.0
    if not bool(held.any()):
        raise ValueError(
            f"with_sac_vortex: no moving cell of these layers lies in the sac of {vortex.part!r}"
        )
    speed = torch.linalg.cross(turn[:, None].expand_as(at), at, dim=0) / sac.radius_mm
    unit = flow.unit + (vortex.share / _MOST * speed * (1.0 - r**2) * held).float()
    note = {
        "part": vortex.part,
        "share": vortex.share,
        "cells": int(held.sum()),
        "status": "assumption",
    }
    return replace(flow, unit=unit, record={**flow.record, "sac_vortex": note})
