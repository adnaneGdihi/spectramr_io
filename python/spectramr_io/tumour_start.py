"""The cell density of a tumour that the maps already hold, from the labels of its compartments.

The labels say between which densities a cell lies, not its density. Inside the lesion the density is the
one that growth itself comes to within those bounds; outside it falls off as ``exp(-r / sqrt(D / rho))``,
the tail of a front that travels at the speed of the logistic equation (derived), so the front goes on
from where the labels put it. SIMULATED. Runs on the device of the maps.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from spectramr_io.growth_step import Step, advance
from spectramr_io.tissue_maps import TissueMaps
from spectramr_io.tissue_ops import spacing, tissue_mask
from spectramr_io.tumour_growth import (
    COMPARTMENTS,
    DENSITY_KNOTS,
    GrowthParams,
    diffusivity,
    face_coefficients,
    longest_step,
)

__all__ = ["held_density"]

#: The density settles for this many times ``1 / rho``.
_SETTLE = 3.0
#: Share of a compartment's range of densities by which a cell stays below the next compartment.
_BELOW = 1e-3


def held_density(
    maps: TissueMaps,
    base: TissueMaps,
    params: GrowthParams | None = None,
    knots: Sequence[float] = DENSITY_KNOTS,
) -> Any:
    """The density of the tumour of ``maps``; ``base`` is ``maps`` without its lesion.

    Its cells keep their compartment: the density reaches ``knots[1:]`` (oedema, rim, core) exactly where
    ``maps`` holds them. A lesion without such a label is taken as rim.
    """
    import torch

    p = params or GrowthParams()
    level = torch.where(maps.lesion >= 0.5, 2, 0)
    for i, name in enumerate(COMPARTMENTS, start=1):
        level = torch.where(tissue_mask(maps, name), i, level)
    floors = torch.tensor(knots, dtype=torch.float32, device=level.device)
    tops = torch.cat([floors[1:], floors.new_ones(1)])
    low, high = floors[level], (tops - _BELOW * (tops - floors))[level]
    high = torch.where(level == len(knots) - 1, 1.0, high)
    inside = level > 0

    d = diffusivity(base, p)
    steps = spacing(base)
    faces = face_coefficients(d, *steps[-2:], steps[0] if d.ndim == 3 else None)
    d_max = max(p.d_white, p.d_grey)
    dt = longest_step(d_max, p.rho, steps)
    zsteps = math.ceil(dt * 2 * d_max / steps[0] ** 2 / 0.9) if faces[2] is not None else 0
    # In the tail the reaction is a loss: its rest state is the decaying exponential.
    rho = torch.where(inside, p.rho, -p.rho).float()
    one = Step(1, dt, rho, False, 0.0, 0.0, zsteps)
    edge = torch.where(d > 0, torch.where(inside, floors[1], 0.0), 0.0)
    u, tail = torch.where(d > 0, low, 0.0), edge
    for _ in range(math.ceil(_SETTLE / (p.rho * dt))):
        tail = torch.where(inside, edge, advance(tail, faces, one))
        u = advance(torch.where(inside, u, tail), faces, one).clamp(low, high)
    return torch.where(d > 0, torch.where(inside, u, tail), 0.0)
