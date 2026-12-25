r"""A tumour grown in a patient by a reaction-diffusion PDE, and the tissue it leaves behind.

.. math:: \partial_t u = \nabla\cdot(D\,\nabla u) + \rho\,u\,(1-u)

``u`` is the cell density over its maximum. ``D`` is larger in white than in grey matter and 0 in
CSF and outside the brain, so no cells cross those borders. SIMULATED: a slice, or a stack of slices
``(z, y, x)`` whose ``slice_mm`` is their spacing. Mass effect and
treatment are those of :mod:`patient_course`. Runs on the device of its tensors.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from spectramr_io.growth_step import Step, advance
from spectramr_io.measured_maps import table_value
from spectramr_io.tissue_maps import TissueMaps

__all__ = ["DENSITY_KNOTS", "GrowthParams", "grow_tumour", "with_tumour"]

#: Densities at which the tissue is host, oedema, rim and core of the tissue table. 0.16 and 0.80 are
#: the T2 and contrast-enhanced T1 edges hypothesised by Swanson et al. 2008 (Br J Cancer,
#: doi:10.1038/sj.bjc.6604125); 0.95 for the core is an assumption.
DENSITY_KNOTS = (0.0, 0.16, 0.8, 0.95)
_COMPARTMENTS = ("oedema", "tumour_rim", "tumour_core")


@dataclass(frozen=True)
class GrowthParams:
    """``rho`` in 1/day; ``d_grey`` and ``d_white`` in mm^2/day.

    Defaults: Swanson et al. 2002 (Br J Cancer, doi:10.1038/sj.bjc.6600021), high grade: rho 0.012,
    mean D 0.13 = 0.5723 d_grey + 0.4277 d_white, with their first approximation d_white = 5 d_grey.
    """

    rho: float = 0.012
    d_grey: float = 0.048
    d_white: float = 0.24

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) and v > 0 for v in (self.rho, self.d_grey, self.d_white)):
            raise ValueError(f"GrowthParams must be positive: {self}")


def _tissue(maps: TissueMaps, *names: str) -> Any:
    ids = [i for i, name in enumerate(maps.label_names) if name in names]
    mask = maps.labels == -1
    for i in ids:
        mask = mask | (maps.labels == i)
    return mask


def grow_tumour(
    maps: TissueMaps,
    site: tuple[int, int],
    days: Sequence[float],
    params: GrowthParams | None = None,
    *,
    initial: Any = None,
    rates: Sequence[tuple[float, float, float]] = (),
    events: Sequence[tuple[float, Any]] = (),
) -> list[Any]:
    """Cell density at each of ``days`` (ascending) after a seed of 2 mm at cell ``site``.

    ``initial`` replaces the seed (``site`` is then unused). ``rates`` are ``(start, stop, k)``:
    between those days cells die at ``k`` per day (log-kill). ``events`` are ``(day, fn)``:
    ``fn(u)`` returns the new density and a bool mask of removed tissue, which no cell enters
    again. An event of a day acts before the density of that day is returned.
    """
    import torch

    p = params or GrowthParams()
    days = [float(d) for d in days]
    if not days or days != sorted(days) or days[0] < 0:
        raise ValueError(f"grow_tumour: days must be ascending and not negative, got {days}")
    white = _tissue(maps, "white_matter", "cerebellar_white")
    grey = _tissue(maps, "cortical_grey", "deep_grey", "cerebellar_grey")
    if initial is None and not bool((white | grey)[site]):
        raise ValueError(f"grow_tumour: site {site} is not in white or grey matter")
    ny, nx = maps.pd.shape[-2:]
    hy, hx = maps.fov_mm[0] / ny, maps.fov_mm[1] / nx
    deep = maps.pd.ndim == 3
    hz = maps.slice_mm
    d = (white * p.d_white + grey * p.d_grey).float()

    def face(a: Any, b: Any, h: float) -> Any:
        return 2 * a * b / (a + b).clamp_min(1e-12) / h**2  # harmonic mean: 0 at a closed border

    def faces(d: Any) -> tuple[Any, Any, Any]:
        dz = face(d[1:], d[:-1], hz) if deep and d.shape[0] > 1 else None
        dy = face(d[..., 1:, :], d[..., :-1, :], hy)
        return dy, face(d[..., 1:], d[..., :-1], hx), dz

    dy, dx, dz = faces(d)
    if initial is None:
        y = (torch.arange(ny, device=d.device) - site[-2])[:, None] * hy
        x = (torch.arange(nx, device=d.device) - site[-1])[None] * hx
        r2 = x**2 + y**2
        if deep:
            z = (torch.arange(d.shape[0], device=d.device) - site[0]) * hz
            r2 = r2 + z[:, None, None] ** 2
        # Cut at 6 mm: a tail across a closed border would grow there into a second tumour.
        u = torch.where((r2 <= 6.0**2) & (d > 0), torch.exp(-r2 / (2 * 2.0**2)), 0.0).float()
    else:
        if initial.shape != d.shape or initial.device != d.device:
            raise ValueError("grow_tumour: initial is not on the maps' grid and device")
        u = torch.where(d > 0, initial.clamp(0, 1), 0.0).float()
    pending = sorted(events, key=lambda e: e[0])
    stops = sorted(
        {*days, *(e[0] for e in pending), *(t for r in rates for t in r[:2])},
    )
    stops = [t for t in stops if 0 <= t <= days[-1]]
    # The explicit step keeps u in [0, 1] when dt (2 D (1/hx^2 + 1/hy^2) + rho) <= 1.
    limit = 0.9 / (2 * max(p.d_white, p.d_grey) * (1 / hx**2 + 1 / hy**2) + p.rho)
    out, now = [], 0.0
    # Each step is far smaller than a thread hand-over: on a shared node a thread pool made it
    # over 400 times slower.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for day in stops:
            steps = math.ceil((day - now) / limit)
            dt = (day - now) / steps if steps else 0.0
            kill = sum(k for start, stop, k in rates if start <= now and day <= stop)
            # Under treatment the growth and kill of a step are solved exactly.
            r = p.rho - kill
            gain = math.exp(r * dt)
            crowding = p.rho * (math.expm1(r * dt) / r if r else dt)
            # The layers diffuse in their own substeps: the in-plane step is that of one slice, so a
            # stack that is uniform in z grows exactly as its slice does.
            zsteps = (
                math.ceil(dt * 2 * max(p.d_white, p.d_grey) / hz**2 / 0.9) if dz is not None else 0
            )
            step = Step(steps, dt, p.rho, bool(kill), gain, crowding, zsteps)
            u = advance(u, (dy, dx, dz), step)
            now = day
            while pending and pending[0][0] <= day:
                u, removed = pending.pop(0)[1](u)
                if removed is not None:
                    d = torch.where(removed, 0.0, d)
                    dy, dx, dz = faces(d)
                    u = torch.where(removed, 0.0, u)
            if day in days:
                out.extend([u] * days.count(day))
    finally:
        torch.set_num_threads(threads)
    return out


def with_tumour(maps: TissueMaps, density: Any, *, visible: float) -> TissueMaps:
    """``maps`` whose tissue follows ``density``; the lesion mask is ``density >= visible``.

    The compartment values are the table's ratios to the median white matter of ``maps``,
    interpolated in log space over :data:`DENSITY_KNOTS`.
    """
    import torch

    if density.shape != maps.pd.shape:
        raise ValueError(f"density {tuple(density.shape)} is not on the maps' grid {maps.pd.shape}")
    if not 0 < visible < 1:
        raise ValueError(f"visible must be in (0, 1), got {visible}")
    white = _tissue(maps, "white_matter")
    u = density.clamp(0, 1)
    knots = torch.tensor(DENSITY_KNOTS, dtype=u.dtype, device=u.device)
    i = torch.bucketize(u, knots[1:-1])
    t = ((u - knots[i]) / (knots[i + 1] - knots[i])).clamp(0, 1)

    def blend(host: Any, quantity: str, *suffix: str) -> Any:
        level = host[white].median().log()
        ratios = [
            sum(table_value(c, quantity + s, 3.0) for s in suffix) / len(suffix)
            for c in _COMPARTMENTS
        ]
        levels = torch.stack([level + math.log(r) for r in ratios])
        base = torch.where(u > 0, host, 1.0).clamp_min(1e-9).log()
        low = torch.where(i == 0, base, levels[(i - 1).clamp_min(0)])
        return torch.where(u > 0, torch.exp(low + t * (levels[i] - low)), host).float()

    ratio = ("_ratio_low", "_ratio_high")
    return replace(
        maps,
        t1_ms=blend(maps.t1_ms, "t1", *ratio),
        t2_ms=blend(maps.t2_ms, "t2", *ratio),
        pd=blend(maps.pd, "pd", "_ratio"),
        adc=blend(maps.adc, "adc", "_ratio"),
        lesion=(density >= visible).float(),
        record={**maps.record, "tumour": "reaction-diffusion growth, no mass effect"},
    )
