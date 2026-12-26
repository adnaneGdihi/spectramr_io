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

from spectramr_io.contrast_signal import Contrast, as_contrast
from spectramr_io.measured_identify import PARAMS, determinable, jacobian, signals
from spectramr_io.measured_object import _image, _record, _unit
from spectramr_io.measured_search import solve_times
from spectramr_io.pulseq import PulseqSequence
from spectramr_io.tissue_maps import TissueMaps

__all__ = ["FittedObject", "determinable", "fit_contrasts"]

_RANGE = {"t1_ms": (50.0, 6000.0), "t2_ms": (5.0, 3000.0)}  # default ranges, ms


@dataclass(frozen=True)
class FittedObject:
    """``maps`` at the images' field. ``undetermined`` (bool) marks background and the voxels the
    contrasts cannot determine, ``ambiguous`` those of them where two solutions fit. ``checked``
    (bool) marks determined voxels that had more distinct contrasts than unknowns, so that the
    misfit could have refused them; elsewhere nothing tests the model or an assumed value. The ``std``
    fields are Cramer-Rao bounds, ``inf`` where undetermined and ``nan`` for an assumed parameter.
    ``residual`` is the sum of the squared misfit in noise units."""

    maps: TissueMaps
    undetermined: Any
    ambiguous: Any
    checked: Any
    t1_std_ms: Any
    t2_std_ms: Any
    pd_std: Any
    residual: Any
    unit: float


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
    min_signal: float = 0.05,
    max_density: float = 2.0,
    unit: float | None = None,
) -> FittedObject:
    """Fit ``images`` ``(y, x)``, one per contrast and registered to each other, at ``field_t``.
    ``noise_std`` is the noise per component of each image. ``assume`` gives ``t1_ms`` or
    ``t2_ms`` (a number or a map) that is not fitted; a set of protocols that does not determine
    the rest is refused by name. ``ranges`` narrows where ``t1_ms`` or ``t2_ms`` are looked for,
    which is an assumption that can remove a second solution. ``foreground`` defaults to the voxels five times above the noise
    in some image. A voxel is undetermined where a bound exceeds ``max_relative_std`` of its value,
    the solution lies on the edge of the range, or the model does not explain the data: a mean
    squared misfit per contrast above ``max_misfit`` (noise units), no contrast reaches
    ``min_signal`` of the density's full signal (a division by almost nothing), or the density is
    above ``max_density``. ``unit`` defaults to the 99th percentile of the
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
        t, ambiguous = solve_times(protocols, y, sigma, start, times, limits)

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
    bad |= (d * sigma[:, None, None]).amax(0) < min_signal

    of_determined = lambda: torch.where(bad, math.nan, rho).flatten().nanquantile(0.99)  # noqa: E731
    scale = _unit("fit_contrasts", unit, of_determined)
    bad |= rho > max_density * scale
    spare = len(set(protocols)) > len(times) + 1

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
        "min_signal": float(min_signal),
        "max_density": float(max_density),
        "checkable": spare,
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
        checked=~bad if spare else torch.zeros_like(bad),
        t1_std_ms=bound("t1_ms"),
        t2_std_ms=bound("t2_ms"),
        pd_std=torch.where(bad, math.inf, std[..., -1] / scale),
        residual=misfit,
        unit=scale,
    )
