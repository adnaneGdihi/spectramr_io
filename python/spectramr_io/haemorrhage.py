"""Blood in the brain: a haematoma and its course, bleeding into a lesion, microbleeds.

The tissue changes here; its T2* and its field come from :func:`tissue_dephasing.with_r2_prime` and
:func:`tissue_susceptibility.carry_susceptibility`. SIMULATED: sizes, places and times without a named source
are assumptions. Runs on the device of the maps.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from spectramr_io import _native
from spectramr_io.blood_products import HAEMOSIDERIN, MAGNETIC, STAGES, stage_of
from spectramr_io.lesion_insert import irregular_mask, lesion_ratios, paint, random_site, soften
from spectramr_io.stroke_course import knotted
from spectramr_io.tissue_maps import TissueMaps
from spectramr_io.tissue_ops import (
    blur,
    by_depth,
    deepest_first,
    displace,
    spacing,
    stack,
    tissue_mask,
    without_lesion,
)

__all__ = [
    "CLOT", "OEDEMA", "RIM_MM", "Bleeding", "bled_course", "haemorrhage_course", "insert_haemorrhage",
    "insert_microbleeds",
]  # fmt: skip

#: ``(day, volume of the blood over that at the start)``. An assumption.
CLOT = ((0.0, 1.0), (14.0, 1.0), (90.0, 0.3))
#: ``(day, volume of the oedema over that of the blood at the start)``: 46 and 39 mL at the first MRI, at most
#: 88 mL, on day 12 (Venkatasubramanian et al. 2011, doi:10.1161/STROKEAHA.110.590646). That the first MRI was on
#: day 1, and that the oedema is gone on day 60, are assumptions.
OEDEMA = ((0.0, 0.0), (1.0, 1.18), (12.0, 2.26), (60.0, 0.0))
#: Thickness of the haemosiderin around old blood, mm. An assumption.
RIM_MM = 2.0
_CHRONIC = STAGES[-1][1]
_BRAIN = ("white_matter", "cortical_grey", "deep_grey", "cerebellum_brainstem")
#: What blood does not stay in.
_EMPTY = ("background", "fat", "bone", "csf", "ventricle")


@dataclass(frozen=True)
class Bleeding:
    """Blood that enters a lesion on ``day``: ``count`` bodies of ``radius_mm`` at places drawn from the seed. One
    large body is a haematoma, many of about 1 mm are petechiae. An assumption throughout."""

    day: float = 1.0
    radius_mm: float = 5.0
    count: int = 1

    def __post_init__(self) -> None:
        if not (math.isfinite(self.day) and self.day >= 0):
            raise ValueError(f"bleeding: day must be finite and not negative: {self}")
        if not (math.isfinite(self.radius_mm) and self.radius_mm > 0) or self.count < 1:
            raise ValueError(f"bleeding: radius_mm must be positive and count at least 1: {self}")


def _paint_blood(maps: TissueMaps, mask: Any, age_days: float) -> TissueMaps:
    """``maps`` with blood of ``age_days`` where ``mask`` is; old blood is fluid in a rim of haemosiderin."""
    name = stage_of(age_days)
    parts = {name: mask}
    if name == _CHRONIC:
        # One sigma inside a straight edge the blurred mask is 0.8413.
        inner = mask & (blur(mask, [RIM_MM / h for h in spacing(maps)]) > 0.8413)
        parts = {HAEMOSIDERIN: mask, name: inner}
    for label, where in parts.items():
        ratios = MAGNETIC[label].ratios()
        maps = paint(maps, soften(maps, where, 0.5), ratios, "white_matter", label)
    return maps


def insert_haemorrhage(
    maps: Any, mask: Any, *, age_days: float, mass_effect: bool = False
) -> Any:
    """Blood that left its vessel ``age_days`` ago where the bool ``mask`` is, on the grid and device of the maps
    (one slice, a Slab or a sequence of slices). After 14 days it is fluid in a rim of haemosiderin.
    ``mass_effect``: the blood pushes the tissue around it aside by its volume of that day (:data:`CLOT`), as a course does."""
    volume, restore = stack(maps, "insert_haemorrhage")
    if mask.shape != volume.pd.shape or mask.device != volume.pd.device:
        raise ValueError(
            f"insert_haemorrhage: mask {tuple(mask.shape)} on {mask.device} is not on the maps' grid "
            f"{tuple(volume.pd.shape)} on {volume.pd.device}"
        )
    mask, added = mask.bool(), 0.0
    if mass_effect and bool(mask.any()):
        cells, cell = int(mask.sum()), math.prod(spacing(volume))
        added = cells * cell * knotted(CLOT, float(age_days)) ** (mask.ndim / 3)
        volume = displace(volume, tuple(mask.nonzero().float().mean(0).tolist()), added)
    out = _paint_blood(volume, mask, float(age_days))
    entry = {"kind": stage_of(age_days), "age_days": float(age_days), "values": "assumption",
             "simulated": True}  # fmt: skip
    if mass_effect:
        entry["added_area_mm2" if mask.ndim == 2 else "added_volume_mm3"] = added
    return restore(out, lambda r: {**r, "inserted": [*r.get("inserted", []), entry]})


def insert_microbleeds(
    maps: Any,
    count: int,
    *,
    seed: int,
    radius_mm: tuple[float, float] = (1.0, 2.5),
    tissues: tuple[str, ...] = _BRAIN,
) -> Any:
    """``count`` microbleeds with radii drawn between ``radius_mm`` in ``tissues``, each at a cell drawn from
    ``seed``. Refused on cells that are wider than the smallest of them."""
    import torch

    volume, restore = stack(maps, "insert_microbleeds")
    low, high = (float(r) for r in radius_mm)
    if count < 1 or not 0 < low <= high:
        raise ValueError(f"insert_microbleeds: count {count}, radius_mm {radius_mm}")
    if max(spacing(volume)[-2:]) > 2 * low:
        raise ValueError(
            f"insert_microbleeds: cells of {max(spacing(volume)[-2:]):.2f} mm are wider than a microbleed of "
            f"radius {low:g} mm; render finer cells (matrix, oversample)"
        )
    own = _native.derive_seed(int(seed), "microbleeds", [])
    draws = torch.rand(count, generator=torch.Generator().manual_seed(own), dtype=torch.float64)
    mask, sites = torch.zeros_like(volume.labels, dtype=torch.bool), []
    for k, share in enumerate(draws.tolist()):
        one = _native.derive_seed(int(seed), "microbleed", [k])
        site, radius = random_site(volume, one, *tissues), low + (high - low) * share
        mask |= irregular_mask(volume, site, radius, seed=one)
        sites.append({"site": list(site), "radius_mm": radius})
    mask &= tissue_mask(volume, *_BRAIN)
    out = paint(volume, soften(volume, mask, 0.5), MAGNETIC["microbleed"].ratios(), "white_matter",
                "microbleed")  # fmt: skip
    entry = {"kind": "microbleed", "sites": sites, "values": "assumption", "simulated": True}
    return restore(out, lambda r: {**r, "inserted": [*r.get("inserted", []), entry]})


def haemorrhage_course(maps: TissueMaps, days: list, items: tuple, seed: int) -> list[TissueMaps]:
    """A haematoma of day 0, the one that ``maps`` hold or one drawn from ``seed``, on each of ``days``: its stage,
    the oedema around it, and the tissue it pushes aside and gives back as it clears."""
    import torch

    base, region = without_lesion(maps), maps.lesion >= 0.5
    held = bool(region.any())
    if held:
        centre = tuple(region.nonzero().float().mean(0).tolist())
    else:
        site = random_site(maps, seed, "white_matter", "deep_grey")
        own = _native.derive_seed(int(seed), "haemorrhage_radius", [])
        radius = 8.0 + 10.0 * float(torch.rand((), generator=torch.Generator().manual_seed(own)))
        region = irregular_mask(maps, site, radius, seed=seed) & ~tissue_mask(maps, *_EMPTY)
        centre = tuple(float(v) for v in site)
    n, cell, share = int(region.sum()), math.prod(spacing(maps)), region.ndim / 3
    measure = "area_mm2" if region.ndim == 2 else "volume_mm3"
    ratios = lesion_ratios("oedema")
    out = []
    for day in days:
        blood = knotted(CLOT, day) ** share
        both = (knotted(CLOT, day) + knotted(OEDEMA, day)) ** share
        # Maps that hold the blood have been pushed aside already.
        added = n * cell * (blood - 1 if held else blood)
        state = displace(base, centre, added)
        order = by_depth(state, region, tissue_mask(state, "white_matter", "deep_grey"))
        ranked = deepest_first(order)
        masks = []
        for size in (blood, both):
            mask = torch.zeros(region.numel(), dtype=torch.bool, device=region.device)
            mask[ranked[: round(size * n)]] = True
            masks.append(mask.reshape(region.shape))
        if both > blood:
            state = paint(state, soften(state, masks[1], 1.0), ratios, "white_matter", "oedema")
        state = _paint_blood(state, masks[0], day)
        notes = {
            "stage": stage_of(day),
            "site": list(centre),
            f"blood_{measure}": float(masks[0].sum()) * cell,
            f"oedema_{measure}": float((masks[1] & ~masks[0]).sum()) * cell,
            f"added_{measure}": added,
            "pushes": [[list(centre), added]],
        }
        out.append(replace(state, record={**maps.record, "course": notes}))
    return out


def bled_course(
    build: Callable[..., list], bleeding: Bleeding, labels: tuple[str, ...], maps: TissueMaps,
    days: list, items: tuple, seed: int,
) -> list[TissueMaps]:  # fmt: skip
    """The course ``build`` whose lesion bleeds: into the first of ``labels`` that it has on that day."""
    import torch

    if bleeding.day > days[-1]:
        return build(maps, days, items, seed)
    # The place is that of the day it bleeds, whichever days are asked for.
    states = dict(zip(all_days := sorted({*days, bleeding.day}), build(maps, all_days, items, seed),
                      strict=True))  # fmt: skip
    then = states[bleeding.day]
    into = next((name for name in labels if bool(tissue_mask(then, name).any())), None)
    if into is None:
        raise ValueError(f"course: no lesion to bleed into on day {bleeding.day:g}")
    sites, lesion = [], then.lesion >= 0.5
    for k in range(bleeding.count):
        one = _native.derive_seed(int(seed), "bleeding", [k])
        sites.append((random_site(then, one, into), one))
    out = []
    for day in days:
        state, age = states[day], day - bleeding.day
        if age >= 0:
            radius = bleeding.radius_mm * knotted(CLOT, age) ** (1 / 3)
            mask = torch.zeros_like(lesion)
            for site, one in sites:
                mask |= irregular_mask(state, site, radius, seed=one)
            state = _paint_blood(state, mask & lesion & ~tissue_mask(state, *_EMPTY), age)
            notes = {"bleeding_stage": stage_of(age), "bleeding_sites": [list(s) for s, _ in sites]}
            state = replace(
                state, record={**state.record, "course": {**state.record["course"], **notes}}
            )
        out.append(state)
    return out
