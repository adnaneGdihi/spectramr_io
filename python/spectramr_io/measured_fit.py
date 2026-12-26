"""T1, T2 and density of each voxel from several registered contrasts of one object.

The signals are matched against those of the protocols (``mrf_match`` of :mod:`solvers`) and the
match is refined by damped Gauss-Newton steps with the density solved in closed form. The
uncertainty is the Cramer-Rao bound at the solution from the noise the caller states; magnitudes are
fitted, so the noise floor of a low signal is not modelled. T1 and T2 are those at the field of the
images. CPU and CUDA follow the images' device.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from spectramr_io import solvers
from spectramr_io.contrast_signal import Contrast, as_contrast
from spectramr_io.measured_identify import PARAMS, determinable, jacobian, signals
from spectramr_io.measured_object import _image, _record, _unit
from spectramr_io.pulseq import PulseqSequence
from spectramr_io.tissue_maps import TissueMaps

__all__ = ["FittedObject", "determinable", "fit_contrasts"]

_RANGE = {"t1_ms": (50.0, 6000.0), "t2_ms": (5.0, 3000.0)}  # default ranges, ms
_GRID, _STEPS = 96, 40
#: Starting bands of the first fitted time. A second solution within ``_TIE`` of the best misfit
#: (squared noise units) whose times differ by ``_APART`` in ln T makes a voxel ambiguous.
_STARTS = 6
_TIE = 9.0
_APART = 0.02


@dataclass(frozen=True)
class FittedObject:
    """``maps`` at the images' field. ``undetermined`` (bool) marks background and the voxels the
    contrasts cannot determine, ``ambiguous`` those of them where two solutions fit. The ``std``
    fields are Cramer-Rao bounds, ``inf`` where undetermined and ``nan`` for an assumed parameter.
    ``residual`` is the sum of the squared misfit in noise units."""

    maps: TissueMaps
    undetermined: Any
    ambiguous: Any
    t1_std_ms: Any
    t2_std_ms: Any
    pd_std: Any
    residual: Any
    unit: float


def _match(
    protocols: list, y: Any, sigma: Any, start: dict, free: list, limits: dict, band: int
) -> dict:
    """The best grid point of the free times of every voxel, by ``mrf_match``, with the first of
    them in band ``band``."""
    import torch

    def axis(n: str) -> Any:
        low, high = (math.log10(v) for v in limits[n])
        if n == free[0]:
            width = (high - low) / _STARTS
            low, high = low + band * width, low + (band + 1) * width
        points = _GRID // _STARTS if n == free[0] else _GRID
        return torch.logspace(low, high, points, dtype=torch.float64, device=y.device)

    axes = {n: axis(n) if n in free else start[n][None] for n in PARAMS[:2]}
    t1, t2 = (g.flatten() for g in torch.meshgrid(axes["t1_ms"], axes["t2_ms"], indexing="ij"))
    keep = t2 <= t1 if len(free) == 2 else torch.ones_like(t1, dtype=torch.bool)
    t1, t2 = t1[keep], t2[keep]
    atoms = signals(protocols, t1, t2, sigma).T
    keep = atoms.norm(dim=1) > 0
    table = torch.stack([t1, t2], dim=1)[keep].float()
    out = solvers.solve(
        "mrf_match",
        y.float().to(torch.complex64),
        arrays={"dictionary": atoms[keep].to(torch.complex64), "table": table},
    )
    best = out.outputs["parameters"].double()
    return {"t1_ms": best[0], "t2_ms": best[1]}


def _solve(
    protocols: list, y: Any, sigma: Any, start: dict, free: list, limits: dict
) -> tuple[dict, Any]:
    """``(times, ambiguous)``: the best of the refined starts, and whether another start ended
    elsewhere with as good a misfit."""
    import torch

    middle = {n: start[n].median() for n in start}
    found = []
    for band in range(_STARTS):
        best = _match(protocols, y, sigma, middle, free, limits, band)
        t = {n: best[n] if n in free else start[n] for n in start}
        t = _refine(protocols, y, sigma, t, free, limits)
        d = signals(protocols, t["t1_ms"], t["t2_ms"], sigma)
        rho = (d * y).sum(0) / (d * d).sum(0).clamp_min(1e-30)
        found.append((t, ((y - rho.clamp_min(0) * d) ** 2).sum(0)))
    cost = torch.stack([c for _, c in found])
    low, pick = cost.min(0)
    all_t = {n: torch.stack([t[n] for t, _ in found]) for n in start}
    t = {n: all_t[n].gather(0, pick[None])[0] for n in start}
    apart = sum((all_t[n] / t[n]).log().abs() > _APART for n in free) > 0
    return t, (apart & (cost <= low + _TIE)).any(0)


def _refine(protocols: list, y: Any, sigma: Any, t: dict, free: list, limits: dict) -> dict:
    """Damped Gauss-Newton on ln T with the density projected out; no host synchronisation."""
    import torch

    k = len(free)
    if not k:
        return t

    def residual(values: dict) -> Any:
        d = signals(protocols, values["t1_ms"], values["t2_ms"], sigma)
        rho = (d * y).sum(0) / (d * d).sum(0).clamp_min(1e-30)
        return y - rho * d

    def moved(values: dict, step: Any) -> dict:
        out = dict(values)
        for i, n in enumerate(free):
            out[n] = (values[n] * torch.exp(step[..., i])).clamp(*limits[n])
        return out

    eye = torch.eye(k, dtype=y.dtype, device=y.device)
    damping = torch.full(y.shape[1:], 1e-2, dtype=y.dtype, device=y.device)
    r = residual(t)
    cost = (r * r).sum(0)
    for _ in range(_STEPS):
        jac = []
        for i in range(k):
            h = torch.zeros((*y.shape[1:], k), dtype=y.dtype, device=y.device)
            h[..., i] = 1e-6
            jac.append((residual(moved(t, h)) - r) / 1e-6)
        jac = torch.stack(jac, dim=-1).movedim(0, -2)
        normal = jac.mT @ jac
        grad = (jac.mT @ r.movedim(0, -1)[..., None])[..., 0]
        scale = torch.diagonal(normal, dim1=-2, dim2=-1) + 1e-12
        matrix = normal + (damping[..., None] * scale)[..., None] * eye
        step = -torch.linalg.solve_ex(matrix, grad[..., None])[0][..., 0]
        step = torch.nan_to_num(step).clamp(-1.0, 1.0)
        trial = moved(t, step)
        r_new = residual(trial)
        cost_new = (r_new * r_new).sum(0)
        better = cost_new < cost
        t = {n: torch.where(better, trial[n], t[n]) for n in t}
        r = torch.where(better, r_new, r)
        cost = torch.where(better, cost_new, cost)
        damping = torch.where(better, damping * 0.3, damping * 8.0).clamp(1e-7, 1e7)
    return t


def fit_contrasts(
    images: Sequence[Any],
    contrasts: Sequence[Contrast | PulseqSequence],
    *,
    field_t: float,
    noise_std: float | Sequence[float],
    fov_mm: tuple[float, float],
    slice_mm: float,
    assume: Mapping[str, Any] | None = None,
    ranges: Mapping[str, tuple[float, float]] | None = None,
    foreground: Any = None,
    max_relative_std: float = 0.5,
    max_misfit: float = 9.0,
    unit: float | None = None,
) -> FittedObject:
    """Fit ``images`` ``(y, x)``, one per contrast and registered to each other, at ``field_t``.
    ``noise_std`` is the noise per component of each image. ``assume`` gives ``t1_ms`` or
    ``t2_ms`` (a number or a map) that is not fitted; a set of protocols that does not determine
    the rest is refused by name. ``ranges`` narrows where ``t1_ms`` or ``t2_ms`` are looked for,
    which is an assumption that can remove a second solution. ``foreground`` defaults to the voxels five times above the noise
    in some image. A voxel is undetermined where a bound exceeds ``max_relative_std`` of its value,
    the solution lies on the edge of the range, or the model does not explain the data: a mean
    squared misfit per contrast above ``max_misfit`` (noise units). ``unit`` defaults to the 99th percentile of the
    density of the determined voxels, assumed to be CSF's 1.
    """
    import torch

    assume = dict(assume or {})
    if len(images) != len(contrasts):
        raise ValueError(f"fit_contrasts: {len(images)} images and {len(contrasts)} contrasts")
    found = determinable(contrasts, field_t, tuple(assume))
    free = [n for n in PARAMS if n not in assume]
    if not any(found.values()):
        raise ValueError(
            f"fit_contrasts: these {len(contrasts)} protocols determine none of {free}; give more "
            "contrasts, or assume= one of t1_ms and t2_ms"
        )
    if lost := [n for n in free if not found[n]]:
        raise ValueError(
            f"fit_contrasts: these protocols do not determine {lost}; assume= t1_ms or t2_ms, "
            "or add a contrast that changes with them"
        )
    protocols = [as_contrast(c, field_t, float(slice_mm)) for c in contrasts]
    values = [_image("fit_contrasts", image, None) for image in images]
    if len({(v.shape, v.device) for v in values}) != 1:
        raise ValueError("fit_contrasts: the images differ in shape or device")
    stack = torch.stack(values)
    levels = [noise_std] * len(values) if isinstance(noise_std, (int, float)) else list(noise_std)
    if len(levels) != len(values) or not all(math.isfinite(v) and v > 0 for v in levels):
        raise ValueError(f"fit_contrasts: noise_std must be positive, one per image, got {levels}")
    sigma = stack.new_tensor(levels)
    y = stack / sigma[:, None, None]
    head = (y > 5.0).any(0) if foreground is None else foreground
    if head.shape != stack.shape[1:] or head.dtype != torch.bool:
        raise ValueError("fit_contrasts: foreground must be a bool map of the images' shape")

    limits = _RANGE | dict(ranges or {})
    if set(limits) != set(_RANGE) or not all(0 < lo < hi for lo, hi in limits.values()):
        raise ValueError(f"fit_contrasts: ranges are (low, high) of t1_ms or t2_ms, got {ranges}")
    start = {}
    for name in PARAMS[:2]:
        value = assume.get(name, math.sqrt(math.prod(limits[name])))
        value = torch.as_tensor(value, dtype=torch.float64, device=y.device)
        if not bool(((value > 0) | (~head if value.ndim else False)).all()):
            raise ValueError(f"fit_contrasts: the assumed {name} must be positive in the head")
        start[name] = value.clamp_min(1e-3).expand(head.shape).clone()
    times = [n for n in free if n != "pd"]
    t, ambiguous = start, torch.zeros_like(head)
    if times:
        t, ambiguous = _solve(protocols, y, sigma, start, times, limits)

    d = signals(protocols, t["t1_ms"], t["t2_ms"], sigma)
    rho = (d * y).sum(0) / (d * d).sum(0).clamp_min(1e-30)
    misfit = ((y - rho * d) ** 2).sum(0)
    columns = [*(rho * jacobian(protocols, t, times, sigma)), d]
    jac = torch.stack(columns, dim=-1).movedim(0, -2)
    fisher = jac.mT @ jac
    length = torch.diagonal(fisher, dim1=-2, dim2=-1).clamp_min(1e-30).sqrt()
    norm = fisher / (length[..., :, None] * length[..., None, :])
    regular = torch.linalg.det(norm) > 1e-10
    eye = torch.eye(len(columns), dtype=y.dtype, device=y.device)
    inverse = torch.linalg.inv_ex(torch.where(regular[..., None, None], norm, eye))[0]
    std = torch.diagonal(inverse, dim1=-2, dim2=-1).clamp_min(0).sqrt() / length
    relative = std.clone()
    relative[..., -1] = std[..., -1] / rho.abs().clamp_min(1e-30)
    edge = torch.zeros_like(head)
    for name in times:
        low, high = limits[name]
        edge |= (t[name] <= low * 1.001) | (t[name] >= high * 0.999)
    bad = ~head | ambiguous | ~regular | edge | (rho <= 0)
    bad |= (relative > max_relative_std).any(-1) | (misfit > max_misfit * len(values))

    of_determined = lambda: torch.where(bad, math.nan, rho).flatten().nanquantile(0.99)  # noqa: E731
    scale = _unit("fit_contrasts", unit, of_determined)

    def bound(name: str) -> Any:
        if name not in times:
            return torch.full_like(rho, math.nan)
        return torch.where(bad, math.inf, t[name] * std[..., times.index(name)])

    fov = (float(fov_mm[0]), float(fov_mm[1]))
    record = _record(stack[0], fov, slice_mm, 1, None, scale, None)
    record["input_noise_std"] = None  # no one level: each image has its own
    record |= {
        "source": "T1, T2 and density fitted to several measured contrasts",
        "measured": [
            f"{len(values)} registered magnitude images",
            *(f"{n} (fitted)" for n in free),
        ],
        "assumed": ["protocol parameters and signal model", "one tissue per voxel", *assume]
        + ([] if unit is not None else ["a density of 1 is the 99th percentile's"]),
        "simulated": ["every later acquisition"],
        "input_noise_per_image": [float(v) for v in levels],
        "contrasts": [c.__dict__.copy() for c in protocols],
        "field_t": float(field_t),
        "max_relative_std": float(max_relative_std),
        "max_misfit": float(max_misfit),
        "ranges_ms": {n: [float(v) for v in limits[n]] for n in limits},
    }
    pd = torch.where(head, rho.clamp_min(0) / scale, 0.0).float()
    zero = torch.zeros_like(pd)
    maps = TissueMaps(
        t1_ms=torch.where(head, t["t1_ms"], 1.0).float(),
        t2_ms=torch.where(head, t["t2_ms"], 1.0).float(),
        pd=pd,
        adc=zero,
        ppm=zero,
        labels=head.to(torch.uint8),
        lesion=zero,
        adc_known=False,
        field_t=float(field_t),
        fov_mm=fov,
        slice_mm=float(slice_mm),
        label_names=("background", "fitted"),
        record=record,
        oversample=1,
    )
    return FittedObject(
        maps=maps,
        undetermined=bad,
        ambiguous=ambiguous & head,
        t1_std_ms=bound("t1_ms"),
        t2_std_ms=bound("t2_ms"),
        pd_std=torch.where(bad, math.inf, std[..., -1] / scale),
        residual=misfit,
        unit=scale,
    )
