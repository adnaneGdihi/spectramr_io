"""The white-matter disease of age over the years: it begins along the ventricles and grows outwards. SIMULATED.

The growth is measured, 0.56 mL a year in people of the community (95 % interval 0.06 to 1.06; Jochems et al. 2022,
doi:10.1212/WNL.0000000000201205). That a slice takes its share of the :data:`HEIGHT_MM` over which the lateral ventricles
reach, where the disease begins and its values are ASSUMPTIONS. Runs on the device of the maps.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

from spectramr_io import _native
from spectramr_io.lesion_insert import lesion_ratios, paint, soften
from spectramr_io.tissue_maps import TissueMaps
from spectramr_io.tissue_ops import blur, spacing, tissue_mask

__all__ = ["HEIGHT_MM", "LABEL", "WhiteMatterCourse", "white_matter_course"]

LABEL = "white_matter_disease"
#: Height over which the disease of the whole brain is spread evenly, mm: that of the lateral ventricles of the twin.
HEIGHT_MM = 36.0


@dataclass(frozen=True)
class WhiteMatterCourse:
    """``start_ml`` is the volume in the whole brain on day 0 where the maps hold no such disease (assumption);
    ``ml_per_year`` its growth."""

    start_ml: float = 5.0
    ml_per_year: float = 0.56

    def __post_init__(self) -> None:
        for name in ("start_ml", "ml_per_year"):
            if not (math.isfinite(v := getattr(self, name)) and v >= 0):
                raise ValueError(
                    f"WhiteMatterCourse: {name} must be finite and not negative, got {v}"
                )


def white_matter_course(
    maps: TissueMaps, days: list, items: tuple, seed: int, options: WhiteMatterCourse | None = None
) -> list[TissueMaps]:
    """The disease that ``maps`` hold, or one along their ventricles, on each of ``days``. It only grows: the cells of a day are
    among those of every later one."""
    import torch

    options = options or WhiteMatterCourse()
    held = tissue_mask(maps, LABEL)
    white = tissue_mask(maps, "white_matter") | held
    steps, cell = spacing(maps), math.prod(spacing(maps))
    source = held if bool(held.any()) else tissue_mask(maps, "ventricle")
    if not bool(source.any()):
        raise ValueError(
            "course: these slices hold no ventricle for the white-matter disease to begin at"
        )
    own = torch.Generator().manual_seed(_native.derive_seed(int(seed), "white_matter_course", []))
    # A smooth field of the seed makes the front uneven.
    rough = torch.randn(tuple(maps.pd.shape), generator=own).to(maps.pd.device)
    rough = blur(rough, [3.0 / h for h in steps])
    order = blur(source, [8.0 / h for h in steps]) * (
        1.0 + 0.5 * rough / rough.std().clamp_min(1e-9)
    )
    order = torch.where(held, 10.0 + order, order)
    ranked = torch.where(white, order, -math.inf).flatten().argsort(descending=True, stable=True)
    ranked = ranked[: int(white.sum())]
    # mm^2 of a slice, or mm^3 of a stack, for each mL of the whole brain.
    flat = maps.pd.ndim == 2
    share = 1e3 / HEIGHT_MM if flat else 1e3 * min(1.0, maps.pd.shape[0] * steps[0] / HEIGHT_MM)
    start = float(held.sum()) * cell if bool(held.any()) else options.start_ml * share
    ratios, measure = lesion_ratios(LABEL), "area_mm2" if flat else "volume_mm3"
    out = []
    for day in days:
        size = start + options.ml_per_year * day / 365.25 * share
        mask = torch.zeros(white.numel(), dtype=torch.bool, device=white.device)
        mask[ranked[: round(size / cell)]] = True
        mask = mask.reshape(white.shape)
        state = maps
        if bool((new := mask & ~held).any()):
            edge = torch.where(held, 0.0, soften(maps, new, 0.5))
            state = paint(maps, edge * white, ratios, "white_matter", LABEL)
        notes = {f"disease_{measure}": float(mask.sum()) * cell, "options": asdict(options)}
        out.append(replace(state, record={**maps.record, "course": notes}))
    return out
