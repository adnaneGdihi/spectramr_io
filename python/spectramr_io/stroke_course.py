"""An infarct over time: its tissue values, its growth in the first days, its swelling, and the tissue that
is lost afterwards.

SIMULATED. The sizes are derived from two studies named below; where a value comes in between is an
assumption. Runs on the device of the maps.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from itertools import pairwise
from typing import Any

from spectramr_io import _native
from spectramr_io.lesion_insert import irregular_mask, lesion_ratios, paint, random_site, soften
from spectramr_io.measured_maps import table_value
from spectramr_io.tissue_maps import TissueMaps
from spectramr_io.tissue_ops import (
    by_depth,
    displace,
    fill,
    spacing,
    tissue_mask,
    values_of,
    without_lesion,
)

__all__ = ["CAVITY", "GROWN", "SIZE", "infarct_size", "knotted", "stroke_course", "stroke_ratios"]

_PARENCHYMA = ("white_matter", "cortical_grey", "deep_grey")
#: Days at which an infarct's cavity starts and is complete, and its final share of the lesion.
CAVITY = (30.0, 90.0, 0.3)
#: ``(day, volume over that at the start)``. SIZE is the lesion: 19.3 mL when acute, 34.3, 18.6 and 15.9 mL on
#: days 5, 30 and 90 (Gaudinski et al. 2008, doi:10.1161/STROKEAHA.107.512269); day 1 is an ASSUMPTION.
SIZE = ((0.0, 1.0), (1.0, 1.5), (5.0, 1.78), (30.0, 0.96), (90.0, 0.82))
#: GROWN is the tissue that has died: SIZE without the swelling, which was 20 % of the expansion after a day and
#: 36 % after a week (Harston et al. 2018, doi:10.1161/STROKEAHA.118.020788). What SIZE is below it, is lost.
GROWN = ((0.0, 1.0), (1.0, 1.4), (5.0, 1.5))


def knotted(points: Sequence[tuple[float, float]], day: float) -> float:
    """``points`` ``(day, value)`` interpolated linearly at ``day``, and held after the last."""
    for (t0, v0), (t1, v1) in pairwise(points):
        if day <= t1:
            return v0 + (v1 - v0) * max(0.0, day - t0) / (t1 - t0)
    return points[-1][1]


def stroke_ratios(day: float) -> dict[str, float]:
    """T1, T2, PD and ADC of an infarct over its host ``day`` days after onset: the ADC falls
    within an hour, is pseudo-normal near day 10 and raised from day 90."""

    # Knot values come from the tissue table; the knot times are assumptions.
    hours9 = 1 + table_value("white_matter", "t2_acute_slope", 3.0) * 9 / table_value(
        "white_matter", "t2", 3.0
    )
    acute = table_value("stroke_acute", "adc_ratio", 3.0)
    sub, late = lesion_ratios("stroke_subacute"), lesion_ratios("stroke_chronic")
    knots = {
        "adc": [(0, 1), (1 / 24, acute), (4, acute),
                (10, sub["adc"]), (90, late["adc"])],
        "t2": [(0, 1), (9 / 24, hours9), (5, sub["t2"]), (10, sub["t2"]),
               (90, late["t2"])],
        "t1": [(0, 1), (9 / 24, 1), (5, sub["t1"]), (90, late["t1"])],
        "pd": [(0, 1), (9 / 24, 1), (5, sub["pd"]), (90, late["pd"])],
    }  # fmt: skip
    return {name: knotted(points, day) for name, points in knots.items()}


def infarct_size(day: float, axes: int = 3) -> tuple[float, float]:
    """The tissue that has died and the size of the lesion on ``day``, over those at the start: volumes, or for
    ``axes`` 2 the areas of a section of a body that keeps its shape."""
    return knotted(GROWN, day) ** (axes / 3), knotted(SIZE, day) ** (axes / 3)


def _first_region(maps: TissueMaps, seed: int) -> Any:
    """The infarct the maps hold, or one drawn from ``seed``."""
    import torch

    region = maps.lesion >= 0.5
    if bool(region.any()):
        return region
    site = random_site(maps, seed, "white_matter", "cortical_grey")
    # Derived: the site of the patient with seed + 1 is drawn from that number itself.
    g = torch.Generator().manual_seed(_native.derive_seed(int(seed), "stroke_radius", []))
    radius = 10.0 + 15.0 * float(torch.rand((), generator=g))
    nx = maps.pd.shape[-1]
    side = torch.arange(nx, device=maps.pd.device) >= nx // 2
    region = irregular_mask(maps, site, radius, seed=seed)
    return region & tissue_mask(maps, *_PARENCHYMA) & (side if site[-1] >= nx // 2 else ~side)


def stroke_course(maps: TissueMaps, days: list, items: tuple, seed: int) -> list[TissueMaps]:
    """The infarct that ``maps`` hold at onset, or one drawn from ``seed``, on each of ``days``."""
    import torch

    base = without_lesion(maps)
    region = _first_region(maps, seed)
    n, axes = int(region.sum()), region.ndim
    centre = tuple(region.nonzero().float().mean(0).tolist())
    nx = region.shape[-1]
    side = torch.arange(nx, device=region.device) >= nx // 2
    around = tissue_mask(base, *_PARENCHYMA) & (side if centre[-1] >= nx // 2 else ~side)
    order = by_depth(base, region, around)
    ranked = order.flatten().argsort(descending=True, stable=True)[: int((order > 0).sum())]
    cell = math.prod(spacing(maps))
    measure = "area_mm2" if axes == 2 else "volume_mm3"
    out = []
    for day in days:
        grown, size = infarct_size(day, axes)
        dead = ranked[: round(grown * n)]
        taken = torch.zeros_like(order).flatten()
        taken[dead] = order.flatten()[dead]
        added = len(dead) * cell * (size / grown - 1)
        # The lesion's plane carries the order, so that the infarct moves with its tissue.
        moved = displace(replace(base, lesion=taken.reshape(order.shape)), centre, added)
        depth, now = moved.lesion.flatten(), moved.lesion > 0
        state = paint(
            replace(moved, lesion=base.lesion),
            soften(maps, now, 1.0),
            stroke_ratios(day),
            None,
            "stroke",
        )
        ramp = min(1.0, max(0.0, (day - CAVITY[0]) / (CAVITY[1] - CAVITY[0])))
        cavity = torch.zeros_like(depth, dtype=torch.bool)
        cavity[depth.topk(round(CAVITY[2] * ramp * int(now.sum()))).indices] = True
        fluid = values_of(base, ("csf", "ventricle"), "csf")
        state = fill(state, cavity.reshape(now.shape), fluid, "csf")
        notes = {
            "cavity_cells": int(cavity.sum()),
            f"infarct_{measure}": float(now.sum()) * cell,
            f"added_{measure}": added,
        }
        out.append(replace(state, record={**maps.record, "course": notes}))
    return out
