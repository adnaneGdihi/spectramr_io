"""Places in the lungs that work less well, for ``lung_xenon`` and ``lung_ventilation``. SIMULATED."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from spectramr_io.slice_layout import cell_positions
from spectramr_io.tissue_ops import tissue_mask

__all__ = ["LungRegion", "lung_mask", "scaled_by_regions"]

FUNCTIONS = ("ventilation", "membrane", "blood")


@dataclass(frozen=True)
class LungRegion:
    """A ball of ``radius_mm`` about ``centre_mm`` ``(x, y)`` in the slice, cut to the lungs. ``ventilation`` is the gas that reaches it, ``membrane`` the uptake of
    the barrier and ``blood`` that of the red cells, each over that of healthy lung."""

    centre_mm: tuple[float, float]
    radius_mm: float
    ventilation: float = 1.0
    membrane: float = 1.0
    blood: float = 1.0

    def __post_init__(self) -> None:
        values = [getattr(self, name) for name in FUNCTIONS]
        if not self.radius_mm > 0 or not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError(f"lung_regions: a region needs a radius and factors >= 0: {self}")


def lung_mask(maps: Any, op: str) -> Any:
    """Bool cells of lung, or a ``ValueError`` where there are none."""
    mask = tissue_mask(maps, "lung") & (maps.pd > 0)
    if not bool(mask.any()):
        raise ValueError(f'{op}: the maps hold no lung; render PatientSpec("heart", ...) or a "thorax"')
    return mask


def scaled_by_regions(maps: Any, regions: Sequence[LungRegion], function: str) -> Any:
    """``(h, w)`` float32: the factor of ``function`` in each cell. Regions that overlap multiply."""
    import torch

    x, y, _ = cell_positions(maps)
    out = torch.ones_like(maps.pd)
    for r in regions:
        inside = torch.hypot(x - r.centre_mm[0], y - r.centre_mm[1]) <= r.radius_mm
        out = out * torch.where(inside, getattr(r, function), 1.0)
    return out
