"""Where the brain of a functional experiment activates and by how much: regions in the cortical grey
matter of each patient, never in a lesion, discs or the networks of ``functional_networks``, and the
true maps that go with them. SIMULATED data."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io.dispatch import exact_products
from spectramr_io.functional_networks import OUTSIDE, Veins, draw_networks, nodes_of
from spectramr_io.functional_noise import spread_factor
from spectramr_io.functional_paradigm import HRF, Events, Rest
from spectramr_io.functional_values import value
from spectramr_io.lesion_insert import irregular_mask, random_site
from spectramr_io.tissue_ops import tissue_mask

__all__ = [
    "NEGATIVE_RATIO",
    "PATIENT_SPREAD",
    "FunctionalSpec",
    "draw_regions",
    "placed_regions",
    "truth_maps",
]

#: Relative standard deviation of the fall of R2* between patients: 0.08 of 0.98 1/s at 3 T, taken as
#: the standard error of six people (10.1016/j.neuroimage.2009.05.015), which it does not say.
PATIENT_SPREAD = 0.2
#: A negative response over the positive one, for ``relative_amplitudes``: about -0.35 % on the side of
#: the moving hand against 0.8 % on the other at 3 T, read off a figure (NeuroImage 94:263).
NEGATIVE_RATIO = -0.45


@dataclass(frozen=True)
class FunctionalSpec:
    """The activation of one patient.

    ``paradigm`` is a tuple of :class:`Events` (one per condition; region ``q`` follows condition
    ``q`` modulo their number) or a :class:`Rest`, which sets the number of regions itself.
    ``amplitude_per_s`` is the fall of R2* in 1/s at 3 T for sustained activity (rest: its standard
    deviation), scaled with ``field / 3``; the default is an ASSUMPTION, within the 0.5 to 1.0 measured
    at 3 T. ``"published"`` takes the measured fall of a task at the field (``functional_values``) and
    is refused with a :class:`Rest`. ``amplitude_spread`` is the relative standard deviation of the
    amplitude between patients and between the regions of one, log-normal of mean 1:
    :data:`PATIENT_SPREAD` is an estimate of the first. ``masks`` bool ``(region, slices, h, w)``
    on the object grid replaces the drawn regions; its cells in a lesion are removed. ``regions``
    (default 3) and ``radius_mm`` (default 10) describe the drawn regions of a task: they are
    refused with ``masks``, and ``regions`` with a :class:`Rest`.

    ``networks`` names networks of ``functional_networks.NETWORKS`` whose nodes replace the drawn
    discs; ``radius_mm`` (default 20, an ASSUMPTION) is then its reach along the cortex. A node that the
    slices do not hold is refused by name; ``outside="drop"`` leaves its region empty, and ``"move"``
    puts it into the nearest cortex of the slices. Network ``i`` follows
    condition ``i`` (modulo their number) or network ``i`` of the :class:`Rest`.
    ``relative_amplitudes``, one per region, multiplies the amplitude; below 0 the response of a task
    is negative (:data:`NEGATIVE_RATIO`). ``veins`` puts draining veins into the regions."""

    paradigm: Any
    seed: int
    regions: int | None = None
    radius_mm: float | None = None
    amplitude_per_s: float | str = 0.8
    hrf: HRF = field(default_factory=HRF)
    masks: Any = None
    amplitude_spread: tuple[float, float] = (0.0, 0.0)
    networks: tuple[str, ...] | None = None
    outside: str = "refuse"
    relative_amplitudes: tuple[float, ...] | None = None
    veins: Veins | None = None

    def __post_init__(self) -> None:
        p = self.paradigm
        if not isinstance(p, Rest):
            if isinstance(p, Events):
                object.__setattr__(self, "paradigm", (p,))
            elif not (isinstance(p, tuple) and p and all(isinstance(e, Events) for e in p)):
                raise ValueError("FunctionalSpec: paradigm is Events, a tuple of Events or Rest")
        if self.masks is not None and (self.regions, self.radius_mm) != (None, None):
            raise ValueError("FunctionalSpec: masks and regions or radius_mm conflict")
        if isinstance(self.paradigm, Rest):
            if self.regions is not None:
                raise ValueError("FunctionalSpec: regions conflicts with Rest, which sets them")
            if self.masks is not None and len(self.masks) < self.paradigm.networks:
                raise ValueError("FunctionalSpec: fewer masks than the networks of Rest")
        if self.regions is not None and (not isinstance(self.regions, int) or self.regions < 0):
            raise ValueError(f"FunctionalSpec: regions must be an int >= 0, got {self.regions!r}")
        if self.radius_mm is not None and not self.radius_mm > 0:
            raise ValueError(f"FunctionalSpec: radius_mm must be positive, got {self.radius_mm}")
        size = self.amplitude_per_s
        if isinstance(size, str):
            if size != "published" or isinstance(self.paradigm, Rest):
                raise ValueError(
                    f"FunctionalSpec: amplitude_per_s is a number or, for a task, 'published', got {size!r}"
                )
        elif not (math.isfinite(size) and size >= 0):
            raise ValueError("FunctionalSpec: amplitude_per_s must be finite and at least 0")
        spread = tuple(float(v) for v in self.amplitude_spread)
        if len(spread) != 2 or not all(0 <= v < 1 for v in spread):
            raise ValueError(
                "FunctionalSpec: amplitude_spread is (patient, region), each in [0, 1)"
            )
        object.__setattr__(self, "amplitude_spread", spread)
        self._check_networks()

    def _check_networks(self) -> None:
        rest = isinstance(self.paradigm, Rest)
        if self.networks is not None:
            object.__setattr__(self, "networks", tuple(self.networks))
            nodes_of(self.networks)
            if self.masks is not None or self.regions is not None:
                raise ValueError("FunctionalSpec: networks conflicts with masks and regions")
            if rest and self.paradigm.networks != len(self.networks):
                raise ValueError(
                    f"FunctionalSpec: {len(self.networks)} networks are named, Rest has "
                    f"{self.paradigm.networks}"
                )
            if rest and self.paradigm.regions_per_network is not None:
                raise ValueError("FunctionalSpec: networks sets the regions_per_network of Rest")
        if self.outside not in OUTSIDE or (self.networks is None and self.outside != "refuse"):
            raise ValueError(
                f"FunctionalSpec: outside is one of {list(OUTSIDE)} and belongs to networks, got "
                f"{self.outside!r}"
            )
        if self.veins is not None and not isinstance(self.veins, Veins):
            raise ValueError(f"FunctionalSpec: veins must be a Veins, got {self.veins!r}")
        if self.relative_amplitudes is None:
            return
        given = tuple(float(v) for v in self.relative_amplitudes)
        object.__setattr__(self, "relative_amplitudes", given)
        if len(given) != self.region_count or not all(map(math.isfinite, given)):
            raise ValueError(
                f"FunctionalSpec: relative_amplitudes needs {self.region_count} finite numbers"
            )
        if rest and min(given, default=0.0) < 0:
            raise ValueError("FunctionalSpec: opposed networks of Rest take between, not a sign")

    def amplitudes(self, field_t: float) -> tuple[np.ndarray, dict]:
        """The fall of R2* of each region at ``field_t``, 1/s, and where its size comes from."""
        if self.amplitude_per_s == "published":
            found = value("bold_r2_star", field_t)
            size, record = found.value, {"status": found.status, "doi": found.doi}
        else:
            size = self.amplitude_per_s * float(field_t) / 3.0
            record = {"status": "assumption", "doi": ()}
        out = np.full(self.region_count, size)
        if self.relative_amplitudes is not None:
            out = out * self.relative_amplitudes
        if any(self.amplitude_spread):
            seed = _native.derive_seed(int(self.seed), "activation_amplitude", [])
            z = np.clip(
                np.random.default_rng(seed).standard_normal(1 + self.region_count), -2.5, 2.5
            )
            patient, region = self.amplitude_spread
            out = out * spread_factor(patient, z[0]) * spread_factor(region, z[1:])
        return out, {**record, "per_region": out.tolist()}

    def conditions(self, count: int) -> list[int]:
        """The condition or network that each of ``count`` regions follows."""
        p = self.paradigm
        if self.networks is not None:
            wide = p.networks if isinstance(p, Rest) else len(p)
            return [i % wide for i, _ in nodes_of(self.networks)]
        if isinstance(p, Rest):
            return [q % p.networks for q in range(count)]
        return [q % len(p) for q in range(count)]

    @property
    def region_count(self) -> int:
        if self.masks is not None:
            return len(self.masks)
        if self.networks is not None:
            return len(nodes_of(self.networks))
        p = self.paradigm
        if isinstance(p, Rest):
            return p.networks * p.per_network
        return 3 if self.regions is None else self.regions


def draw_regions(maps: Sequence[Any], spec: FunctionalSpec) -> Any:
    """The masks of :func:`placed_regions`."""
    return placed_regions(maps, spec)[0]


def placed_regions(maps: Sequence[Any], spec: FunctionalSpec) -> tuple[Any, list[dict] | None]:
    """Bool ``(region, slices, h, w)``, disjoint, on the maps' device, and the place of each region
    of a network, None without ``networks``."""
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
        return given & healthy, None
    grey = torch.stack([tissue_mask(m, "cortical_grey") for m in maps]) & healthy
    if spec.networks is not None:
        return draw_networks(
            maps, grey, spec.networks, spec.radius_mm or 20.0, spec.seed, spec.outside
        )
    radius = 10.0 if spec.radius_mm is None else float(spec.radius_mm)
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
        disc = irregular_mask(maps[s], centre, radius, seed=site_seed)
        out[q, s] = disc & free[s]
        taken |= out[q]
    return out, None


def truth_maps(masks: Any, amplitude_per_s: Any, oversample: int) -> dict[str, Any]:
    """On the image grid ``(slices, ny, nx)``: ``region_fraction`` ``(region, ...)``, the share of
    a voxel in each region; ``amplitude_per_s``, the fall of R2* at sustained activity averaged
    over the voxel, from that of each region (or one for all); ``activation``, bool, voxels more than half active."""
    import torch

    region, slices, h, w = masks.shape
    flat = masks.reshape(region * slices, 1, h, w).float()
    if region:
        flat = torch.nn.functional.avg_pool2d(flat, oversample)
    fraction = flat.reshape(region, slices, h // oversample, w // oversample)
    size = np.zeros(region) + np.asarray(amplitude_per_s, dtype=np.float64)
    active = torch.as_tensor(size != 0, device=masks.device)
    union = fraction.sum(0)
    if region and (size == size[0]).all():
        mean, union = union * float(size[0]), union * float(size[0] != 0)
    else:
        each = torch.as_tensor(size, device=masks.device).float()
        with exact_products(fraction):
            mean = torch.einsum("q,q...->...", each, fraction)
        union = fraction[active].sum(0)
    return {
        "region_fraction": fraction,
        "amplitude_per_s": mean,
        "activation": union > 0.5,
    }
