"""Multiple sclerosis over time: lesions that appear, enhance and shrink for as long as the course runs.

SIMULATED. Rates, sizes and times are assumptions. Runs on the device of the maps.
"""

from __future__ import annotations

import math
from dataclasses import replace

from spectramr_io import _native
from spectramr_io.lesion_insert import irregular_mask, lesion_ratios, paint, random_site, soften
from spectramr_io.tissue_maps import TissueMaps
from spectramr_io.tissue_ops import tissue_mask

__all__ = ["ACTIVE_DAYS", "PER_YEAR", "RESIDUAL", "SHRINK_DAYS", "YEAR", "ms_course", "onsets"]

#: Days a lesion grows and enhances, the share of its radius that stays, and the time constant of its shrinking.
ACTIVE_DAYS, RESIDUAL, SHRINK_DAYS = 28.0, 0.6, 56.0
#: Fewest and most new lesions in a year, each number as likely: 5.5 a year on average.
PER_YEAR = (3, 8)
YEAR = 365.0


def onsets(seed: int, until: float) -> list[tuple[float, float, int]]:
    """``(onset day, peak radius in mm, seed of the lesion)`` of the lesions of ``seed`` before the day
    ``until``. Every year has draws of its own, so a longer course only adds lesions."""
    import torch

    out = []
    for year in range(math.floor(until / YEAR) + 1):
        # The first year's draws are those of the seed itself.
        own = int(seed) if year == 0 else _native.derive_seed(int(seed), "ms_year", [year])
        g = torch.Generator().manual_seed(own)
        low, high = PER_YEAR
        count = low + int(torch.randint(high - low + 1, (), generator=g))
        draws = torch.rand(count, 2, generator=g, dtype=torch.float64).tolist()
        for k, (when, size) in enumerate(draws):
            first = year == 0 and k == 0  # a course starts with a lesion
            day = 0.0 if first else YEAR * (year + when)
            out.append((day, 2.0 + 4.0 * size, (own * 1009 + k) % 2**63))
    return [lesion for lesion in out if lesion[0] < until]


def ms_course(maps: TissueMaps, days: list, items: tuple, seed: int) -> list[TissueMaps]:
    """``maps`` with the lesions of each of ``days`` added to those they hold."""
    import torch

    lesions = [
        (onset, peak, random_site(maps, own, "white_matter"), own)
        for onset, peak, own in onsets(seed, max(days))
    ]
    ratios = lesion_ratios("ms_lesion")
    white = tissue_mask(maps, "white_matter")
    out = []
    for day in days:
        groups = {"ms_lesion": torch.zeros_like(white), "ms_enhancing": torch.zeros_like(white)}
        shown = []
        for onset, peak, site, lesion_seed in lesions:
            age = day - onset
            if age <= 0:
                continue
            active = age <= ACTIVE_DAYS
            late = RESIDUAL + (1 - RESIDUAL) * math.exp(-(age - ACTIVE_DAYS) / SHRINK_DAYS)
            radius = peak * (age / ACTIVE_DAYS if active else late)
            mask = irregular_mask(maps, site, radius, seed=lesion_seed) & white
            groups["ms_enhancing" if active else "ms_lesion"] |= mask
            shown.append({"onset_day": onset, "radius_mm": radius, "enhancing": active})
        state = maps
        for label, mask in groups.items():
            state = paint(state, soften(maps, mask, 0.5), ratios, "white_matter", label)
        out.append(replace(state, record={**maps.record, "course": {"lesions": shown}}))
    return out
