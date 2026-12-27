"""Tumour growth whose ``D`` and rate vary in space, with optional satellite seeds.

The fields are drawn from a seed on a 2 mm lattice and interpolated onto the maps, so one patient
keeps its fields at every grid. The default numbers are a shape-only fit to 2-D lesion masks at one
time point; the time scale is that of :class:`GrowthParams`. SIMULATED.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from spectramr_io.tissue_maps import TissueMaps
from spectramr_io.tumour_growth import DENSITY_KNOTS, GrowthFields, GrowthParams, grow_tumour

__all__ = [
    "LATTICE_MM",
    "REDRAWS",
    "HeterogeneousGrowth",
    "coefficient_fields",
    "correlated_noise",
    "draw_satellites",
    "first_visible",
    "grow_heterogeneous",
    "seed_density",
    "tissue_density",
]

LATTICE_MM = 2.0
#: Bounds of ``log`` D scale and ``log`` rate / rho.
LOG_D, LOG_R = 0.7, 1.0
_SATELLITES = 6
#: Further draws of a patient's fields while its tumour stays invisible.
REDRAWS = 8


@dataclass(frozen=True)
class HeterogeneousGrowth:
    """Lengths and distances in mm. ``rim`` and ``core`` are the densities at the edges of the rim
    and the core. ``sigma_fine`` adds a second field to the rate; ``satellites`` is the mean number
    of further seeds, at ``satellite_mm`` times 0.5 to 1.5 from the first."""

    sigma_d: float = 0.663
    sigma_r: float = 0.828
    length_d: float = 6.99
    length_r: float = 5.84
    rim: float = 0.474
    core: float = 0.906
    sigma_fine: float = 0.0
    length_fine: float = 4.0
    satellites: float = 2.2
    satellite_mm: float = 24.8
    satellite_amplitude: float = 0.31

    def __post_init__(self) -> None:
        lengths = (self.length_d, self.length_r, self.length_fine, self.satellite_mm)
        spreads = (self.sigma_d, self.sigma_r, self.sigma_fine, self.satellites)
        if not (
            all(math.isfinite(v) and v > 0 for v in lengths)
            and all(math.isfinite(v) and v >= 0 for v in spreads)
            and DENSITY_KNOTS[1] < self.rim < self.core < 1
            and 0 < self.satellite_amplitude <= 1
        ):
            raise ValueError(f"HeterogeneousGrowth is out of range: {self}")


def correlated_noise(batch: int, cells: Sequence[int], length_mm: float, gen: Any) -> Any:
    """``(batch, *cells)`` unit-variance noise on the lattice, 2 or 3 axes, filtered by a Gaussian
    of standard deviation ``length_mm``. Drawn on the host."""
    import torch

    sigma = length_mm / LATTICE_MM
    half = math.ceil(3 * sigma)
    kernel = torch.exp(-0.5 * (torch.arange(-half, half + 1.0) / sigma) ** 2)
    kernel = kernel / kernel.norm()
    noise = torch.randn((batch, 1, *(c + 2 * half for c in cells)), generator=gen)
    convolve = torch.nn.functional.conv2d if len(cells) == 2 else torch.nn.functional.conv3d
    for axis in range(len(cells)):
        shape = [1] * (2 + len(cells))
        shape[2 + axis] = len(kernel)
        noise = convolve(noise, kernel.reshape(shape))
    return noise[:, 0]


def coefficient_fields(
    batch: int, cells: Sequence[int], growth: HeterogeneousGrowth, rho: float, gen: Any
) -> tuple[Any, Any]:
    """``D``'s scale and the rate (1/day), each ``(batch, *cells)`` on the lattice, on the host."""
    log_d = growth.sigma_d * correlated_noise(batch, cells, growth.length_d, gen)
    log_r = growth.sigma_r * correlated_noise(batch, cells, growth.length_r, gen)
    if growth.sigma_fine:
        log_r += growth.sigma_fine * correlated_noise(batch, cells, growth.length_fine, gen)
    return log_d.clamp(-LOG_D, LOG_D).exp(), rho * log_r.clamp(-LOG_R, LOG_R).exp()


def draw_satellites(batch: int, ndim: int, growth: HeterogeneousGrowth, gen: Any) -> tuple:
    """Offsets ``(batch, K, ndim)`` in mm from the first seed and their amplitudes ``(batch, K)``;
    seed 0 is the first itself and an amplitude 0 is no seed."""
    import torch

    k = _SATELLITES + 1
    offsets = torch.zeros(batch, k, ndim)
    weights = torch.zeros(batch, k)
    weights[:, 0] = 1.0
    if not growth.satellites:
        return offsets, weights
    mean = torch.full((batch, 1), float(growth.satellites))
    count = torch.poisson(mean, generator=gen)
    direction = torch.randn(batch, k - 1, ndim, generator=gen)
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    distance = growth.satellite_mm * (0.5 + torch.rand(batch, k - 1, 1, generator=gen))
    offsets[:, 1:] = direction * distance
    weights[:, 1:] = torch.where(torch.arange(k - 1) < count, growth.satellite_amplitude, 0.0)
    return offsets, weights


def seed_density(shape: Sequence[int], spacing: Sequence[float], centres: Any, weights: Any) -> Any:
    """The largest of the seeds (2 mm Gaussians cut at 6 mm) at ``centres`` ``(..., K, ndim)`` mm,
    scaled by ``weights`` ``(..., K)``: ``(..., *shape)`` on the device of ``centres``."""
    import torch

    device = centres.device
    r2: Any = 0.0
    for axis, (n, h) in enumerate(zip(shape, spacing, strict=True)):
        view = [1] * len(shape)
        view[axis] = n
        at = (torch.arange(n, device=device) * h).reshape(view)
        r2 = r2 + (at - centres[..., axis].reshape(*centres.shape[:-1], *[1] * len(shape))) ** 2
    u = torch.where(r2 <= 6.0**2, torch.exp(-r2 / (2 * 2.0**2)), 0.0)
    return (u * weights.reshape(*weights.shape, *[1] * len(shape))).amax(-len(shape) - 1).float()


def tissue_density(density: Any, growth: HeterogeneousGrowth, *, inverse: bool = False) -> Any:
    """``density`` with ``growth``'s rim and core levels moved onto :data:`DENSITY_KNOTS`, which
    :func:`with_tumour` reads; ``inverse`` goes back."""
    import torch

    levels = (0.0, DENSITY_KNOTS[1], growth.rim, growth.core, 1.0)
    knots = (*DENSITY_KNOTS, 1.0)
    source, target = (knots, levels) if inverse else (levels, knots)
    x, y = density.new_tensor(source), density.new_tensor(target)
    at = torch.bucketize(density.contiguous(), x[1:-1].contiguous())
    t = (density - x[at]) / (x[at + 1] - x[at])
    return y[at] + t * (y[at + 1] - y[at])


def grow_heterogeneous(
    maps: TissueMaps,
    site: tuple[int, ...],
    days: Sequence[float],
    params: GrowthParams | None = None,
    growth: HeterogeneousGrowth | None = None,
    *,
    seed: int,
    initial: Any = None,
    rates: Sequence[tuple[float, float, float]] = (),
    events: Sequence[tuple[float, Any]] = (),
    draw: int = 0,
) -> list[Any]:
    """:func:`grow_tumour` with the fields of ``seed`` (3-D on a stack). Without ``initial`` the
    seed at ``site`` and its satellites start it. ``draw`` above 0 draws another set of fields and
    satellites for the same patient. The densities are not yet :func:`tissue_density`."""
    import torch

    params, growth = params or GrowthParams(), growth or HeterogeneousGrowth()
    ny, nx = maps.pd.shape[-2:]
    spacing = (maps.fov_mm[0] / ny, maps.fov_mm[1] / nx)
    if maps.pd.ndim == 3:
        spacing = (maps.slice_mm, *spacing)
    cells = [
        max(1, math.ceil(n * h / LATTICE_MM - 1e-9))
        for n, h in zip(maps.pd.shape, spacing, strict=True)
    ]
    sub = (int(seed) ^ 0x68657465726F) + int(draw) * 0x9E3779B97F4A7C15
    gen = torch.Generator().manual_seed(sub % 2**63)
    d_scale, rate = coefficient_fields(1, cells, growth, params.rho, gen)
    mode = "bilinear" if len(cells) == 2 else "trilinear"
    d_scale, rate = (
        torch.nn.functional.interpolate(
            f[None].to(maps.pd.device), size=maps.pd.shape, mode=mode, align_corners=False
        )[0, 0]
        for f in (d_scale, rate)
    )
    if initial is None:
        offsets, weights = draw_satellites(1, len(spacing), growth, gen)
        centre = torch.tensor([i * h for i, h in zip(site, spacing, strict=True)])
        initial = seed_density(
            maps.pd.shape,
            spacing,
            (centre + offsets[0]).to(maps.pd.device),
            weights[0].to(maps.pd.device),
        )
    fields = GrowthFields(d_scale, rate, torch.zeros_like(rate))
    return grow_tumour(
        maps, site, days, params, initial=initial, rates=rates, events=events, fields=fields
    )


def first_visible(
    grow: Any, growth: HeterogeneousGrowth, visible: float, start: int = 0
) -> tuple[list[Any], int]:
    """The densities of ``grow(draw)`` and the draw, for the first of ``start`` to
    ``start + REDRAWS`` at which some density reaches ``visible`` once on the knots; the last draw
    if none does. It conditions a patient labelled with a tumour on having one to see."""
    for draw in range(start, start + REDRAWS + 1):
        densities = grow(draw)
        if any(bool((tissue_density(u, growth) >= visible).any()) for u in densities):
            break
    return densities, draw
