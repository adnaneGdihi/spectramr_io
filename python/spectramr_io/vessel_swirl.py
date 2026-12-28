r"""Blood that turns about the axis of its vessel while it moves on: helical flow. SIMULATED.

``vessel_volume.vessel_flow(swirl=Swirl("aorta", 0.3))`` adds to the velocity of a vessel the speed

.. math:: v_\theta(r) = c\, \frac{r}{R}\, v_s(r)

round the axis, with ``v_s`` the speed along it and ``c`` such that the largest ``v_\theta`` of a section is ``share``
of the speed on the axis. It does not depend on the angle, so it has no divergence and carries nothing
through a section, whatever ``v_s`` does along the vessel: the volume flow stays as it was. It follows the waveform of its
vessel. The size, and that the turn follows the parabola, are ASSUMPTIONS; no pressure drives it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

__all__ = ["Swirl", "with_swirl"]


@dataclass(frozen=True)
class Swirl:
    """``share`` is the largest speed round the axis of ``vessel`` over the speed on the axis, positive for a
    right-handed screw along the flow."""

    vessel: str
    share: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.share) and 0 < abs(self.share) <= 1):
            raise ValueError(f"Swirl share must be in [-1, 1] and not 0, got {self.share}")


def with_swirl(
    flow: Any, layers: Sequence[Any], swirl: Swirl, vessel: int, path: Any, profile: str
) -> Any:
    """``flow`` (a ``volume_flow.VolumeFlow``) whose number ``vessel``, along ``path`` or, without one, drawn through
    the layers, turns as ``swirl`` says."""
    import torch

    from spectramr_io.vessel_flow import _positions
    from spectramr_io.vessel_path import near_path
    from spectramr_io.vessel_volume import _cell, _heights

    y, x = _positions(layers[0])
    own = (flow.vessel == vessel).nonzero()[:, 0]
    cells, size = flow.cells[own], _cell(layers[0])
    if path is None:
        layer, flat = cells // y.numel(), cells % y.numel()
        at = torch.stack([x.flatten()[flat], y.flatten()[flat]])
        many = torch.bincount(layer, minlength=len(layers)).clamp_min(1)
        middle = torch.stack([torch.bincount(layer, v, minlength=len(layers)) / many for v in at])
        off = torch.cat([at - middle[:, layer], torch.zeros_like(at[:1])])
        along = torch.zeros_like(off)
        along[2] = flow.unit[2, own].sign().double()
        radius = (many[layer] * size[0] * size[1] / math.pi).sqrt()
    else:
        found, _, off, along = near_path(path, y, x, _heights(layers), size)
        order = found.argsort()
        at = order[torch.searchsorted(found[order], cells)]
        off, along, radius = off[:, at], along[:, at], path.radius_mm
    speed = (flow.unit[:, own].double() * along).sum(0)
    # r (1 - r^2) is at most 2 / sqrt(27).
    most = 1.0 if profile == "plug" else 2.0 / math.sqrt(27.0)
    unit = flow.unit.clone()
    round_ = torch.linalg.cross(along, off, dim=0) / radius
    unit[:, own] += (swirl.share / most * speed * round_).float()
    return replace(flow, unit=unit, record={**flow.record, "swirl": [swirl.vessel, swirl.share]})
