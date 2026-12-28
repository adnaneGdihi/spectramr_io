r"""Blood that circles in an aneurysm. SIMULATED.

The flow of a net (``net_volume``) has no inertia: it takes the easiest way, and a sac stays almost at rest. Blood with inertia crosses the neck and
turns round in the sac. :class:`SacVortex`, given to ``vessel_separation.with_exchange``, adds that turn as a reduced model,

.. math:: v = c\,(1 - r^2/R^2)\; n \times r ,

inside the ball of the sac, of centre 0 and radius ``R``, about the axis ``n`` across the parent artery and the neck. It has no divergence, is 0 at the
wall and runs along every sphere, so nothing enters or leaves the ball and the volume flow of every
artery stays as it was. Its largest speed is ``share`` of that on the axis of the reference artery and follows the waveform.

LIMITS: the size is an ASSUMPTION to be chosen; no pressure or viscosity drives it; the jet at the neck, the separation behind a
fork and the wall shear stress are not in it (``vessel_separation`` has models of the first two). For those bring the field of a flow solver with ``flow_import``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["SacVortex", "sac_frame", "turned"]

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


def sac_frame(net: Any, one: Any) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    """The sac on ``one.part`` of ``net``, its centre, where it points and the way of the artery beside it, unit vectors."""
    name, who = f"{one.part}_sac", type(one).__name__
    if name not in net.parts:
        raise ValueError(
            f"{who}: {one.part!r} has no aneurysm; add one with vessel_disease.with_aneurysm"
        )
    sac, (_, axis, tangent) = net.parts[name], net.parts[one.part].dense(0.1)
    ends = sac.points_mm
    centre, way = ends.mean(0), ends[-1] - ends[0]
    along = tangent[int(np.linalg.norm(axis - centre, axis=1).argmin())]
    return sac, centre, way / np.linalg.norm(way), along


def turned(flow: Any, net: Any, one: SacVortex, places: Any, grid: tuple) -> tuple[Any, Any]:
    """The speed that ``one`` adds at ``places`` ``(3, n)`` mm, over that of the reference artery, and the cells it reaches."""
    import torch

    sac, centre, way, along = sac_frame(net, one)
    # At the neck, on the side of -way, the blood goes along the artery.
    turn = np.cross(along, way)
    on = lambda v: torch.as_tensor(v, device=places.device, dtype=places.dtype)[:, None]  # noqa: E731
    at = places - on(centre)
    r = at.norm(dim=0) / sac.radius_mm
    speed = torch.linalg.cross(on(turn / np.linalg.norm(turn)).expand_as(at), at, dim=0)
    return one.share / _MOST / sac.radius_mm * speed * (1.0 - r**2), r < 1.0
