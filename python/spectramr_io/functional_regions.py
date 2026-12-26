"""Where the brain of a functional experiment activates: regions in the cortical grey matter of
each patient, never in a lesion, and the true maps that go with them. SIMULATED data."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from spectramr_io.functional_paradigm import HRF, Events, Rest
from spectramr_io.lesion_insert import irregular_mask, random_site
from spectramr_io.tissue_ops import tissue_mask

__all__ = ["FunctionalSpec", "draw_regions", "truth_maps"]


@dataclass(frozen=True)
class FunctionalSpec:
    """The activation of one patient.

    ``paradigm`` is a tuple of :class:`Events` (one per condition; region ``q`` follows condition
    ``q`` modulo their number) or a :class:`Rest`, which sets the number of regions itself.
    ``amplitude_per_s`` is the fall of R2* in 1/s at 3 T for sustained activity (rest: its standard
    deviation), scaled with ``field / 3``; an ASSUMPTION. ``masks`` bool ``(region, slices, h, w)``
    on the object grid replaces the drawn regions; its cells in a lesion are removed."""

    paradigm: Any
    seed: int
    regions: int = 3
    radius_mm: float = 10.0
    amplitude_per_s: float = 0.8
    hrf: HRF = field(default_factory=HRF)
    masks: Any = None

    def __post_init__(self) -> None:
        p = self.paradigm
        if not isinstance(p, Rest):
            if isinstance(p, Events):
                object.__setattr__(self, "paradigm", (p,))
            elif not (isinstance(p, tuple) and p and all(isinstance(e, Events) for e in p)):
                raise ValueError("FunctionalSpec: paradigm is Events, a tuple of Events or Rest")
        if not isinstance(self.regions, int) or self.regions < 0 or not self.radius_mm > 0:
            raise ValueError(f"FunctionalSpec: regions >= 0 and radius_mm > 0, got {self.regions}")
        if not (math.isfinite(self.amplitude_per_s) and self.amplitude_per_s >= 0):
            raise ValueError("FunctionalSpec: amplitude_per_s must be finite and at least 0")

    def conditions(self, count: int) -> list[int]:
        """The condition or network that each of ``count`` regions follows."""
        p = self.paradigm
        if isinstance(p, Rest):
            return [q % p.networks for q in range(count)]
        return [q % len(p) for q in range(count)]

    @property
    def region_count(self) -> int:
        if self.masks is not None:
            return len(self.masks)
        p = self.paradigm
        return p.networks * p.regions_per_network if isinstance(p, Rest) else self.regions


def draw_regions(maps: Sequence[Any], spec: FunctionalSpec) -> Any:
    """Bool ``(region, slices, h, w)``, disjoint, on the maps' device."""
    import torch

    first = maps[0]
    healthy = torch.stack([m.lesion for m in maps]) <= 0
    shape = (spec.region_count, len(maps), *first.pd.shape)
    if spec.masks is not None:
        given = torch.as_tensor(spec.masks, device=first.pd.device)
        if given.dtype != torch.bool or tuple(given.shape) != shape:
            raise ValueError(f"FunctionalSpec: masks must be bool {shape}")
        if bool((given.sum(0) > 1).any()):
            raise ValueError("FunctionalSpec: the masks of the regions overlap")
        return given & healthy
    grey = torch.stack([tissue_mask(m, "cortical_grey") for m in maps]) & healthy
    out = torch.zeros(shape, dtype=torch.bool, device=first.pd.device)
    g = torch.Generator().manual_seed(int(spec.seed))
    taken = torch.zeros_like(grey)
    for q in range(spec.region_count):
        free = grey & ~taken
        usable = [s for s in range(len(maps)) if bool(free[s].any())]
        if not usable:
            raise ValueError(f"no cortical grey matter is left for region {q}; ask for fewer")
        s = usable[int(torch.randint(len(usable), (1,), generator=g))]
        site_seed = int(torch.randint(2**31, (1,), generator=g))
        allowed = replace(maps[s], labels=maps[s].labels.masked_fill(~free[s], 0))
        centre = random_site(allowed, site_seed, "cortical_grey")
        disc = irregular_mask(maps[s], centre, spec.radius_mm, seed=site_seed)
        out[q, s] = disc & free[s]
        taken |= out[q]
    return out


def truth_maps(masks: Any, amplitude_per_s: float, oversample: int) -> dict[str, Any]:
    """On the image grid ``(slices, ny, nx)``: ``region_fraction`` ``(region, ...)``, the share of
    a voxel in each region; ``amplitude_per_s``, the fall of R2* at sustained activity averaged
    over the voxel; ``activation``, bool, voxels more than half active."""
    import torch

    region, slices, h, w = masks.shape
    flat = masks.reshape(region * slices, 1, h, w).float()
    if region:
        flat = torch.nn.functional.avg_pool2d(flat, oversample)
    fraction = flat.reshape(region, slices, h // oversample, w // oversample)
    union = fraction.sum(0)
    return {
        "region_fraction": fraction,
        "amplitude_per_s": union * float(amplitude_per_s),
        "activation": union > 0.5,
    }
