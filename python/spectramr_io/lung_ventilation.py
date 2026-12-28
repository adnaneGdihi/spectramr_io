"""Ventilation from protons: lungs that darken as they fill, seen in images of free breathing. SIMULATED.

:func:`ventilation_series` renders a chest with ``LungBreath`` at every image of a sinusoidal breath, scans it and keeps the true share of fresh gas. :func:`fractional_ventilation` reads
that share back from the change of the lung signal at the breathing frequency, over a region, as Fourier decomposition does (doi:10.1002/mrm.24236). In healthy people such
methods gave 0.14 from the signal and 0.11 from the volume (doi:10.1002/mrm.70239); the default breath of 500 ml into 2800 ml has 0.15.

The images are not registered: the regions follow the drawn lungs. Not modelled: perfusion and its own frequency, T2* that changes with the breath, breaths of unequal depth, motion within an image.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

from spectramr_io.lung_regions import LungRegion, lung_mask, scaled_by_regions

__all__ = ["VentilationSeries", "fractional_ventilation", "ventilation_series"]


@dataclass(frozen=True)
class VentilationSeries:
    """``kspace`` complex64 ``(frame, coil, ny, nx)`` at ``times_s``; ``lung`` float32 ``(frame, ny, nx)`` the share of each voxel that is lung; ``ventilation`` ``(frame, ny, nx)`` the truth:
    the share of the gas at full breath that is fresh, 0 outside the lungs."""

    kspace: Any
    times_s: tuple[float, ...]
    period_s: float
    lung: Any
    ventilation: Any
    record: dict
    simulated: bool = True


def ventilation_series(
    spec: Any, seq: Any, scanner: Any, *, matrix: tuple[int, int], fov_mm: tuple[float, float], frames: int = 24,
    interval_s: float = 0.4, period_s: float = 4.8, noise_seed: int | None, regions: Sequence[LungRegion] = (),
    slice_index: int = 0, device: Any = "cpu", run: Callable[..., Any] | None = None,
) -> VentilationSeries:  # fmt: skip
    """``seq`` is run by ``scan`` (or ``run`` of the same call) at each frame of ``spec``, a heart with ``lungs=LungBreath(...)``. In a region the
    lung takes in ``ventilation`` times the air of the rest."""
    import torch
    from torch.nn import functional as F

    from spectramr_io import _native
    from spectramr_io.patient_twin import render_phases
    from spectramr_io.scanner_twin import scan

    if getattr(spec, "lungs", None) is None:
        raise ValueError("lung_ventilation: give the spec lungs=LungBreath(...), or its lungs keep one density")  # fmt: skip
    if frames < 5 or not (interval_s > 0 and period_s > 2 * interval_s):
        raise ValueError("lung_ventilation: needs 5 frames or more, and over two of them a breath")
    run = scan if run is None else run
    air = spec.lungs
    times = tuple(i * interval_s for i in range(frames))
    breaths = [0.5 - 0.5 * math.cos(2 * math.pi * t / period_s) for t in times]
    maps = render_phases(spec, [(b, 0.0) for b in breaths], matrix=matrix, fov_mm=fov_mm, slice_index=slice_index,
                         field_t=float(scanner.field_t), device=device)  # fmt: skip
    k, share, truth = [], [], []
    pool = lambda t, m: F.avg_pool2d(t[None, None], m.oversample)[0, 0]  # noqa: E731
    for i, (m, b) in enumerate(zip(maps, breaths, strict=True)):
        lung = lung_mask(m, "lung_ventilation")
        own = scaled_by_regions(m, regions, "ventilation") * air.tidal_ml
        if regions:
            # The drawn density is that of the whole lung; here each cell has its own breath.
            density = air.rest_ml / (air.rest_ml + b * own) / air.density(b)
            m = replace(m, pd=torch.where(lung, m.pd * density, m.pd))
        seed = None if noise_seed is None else _native.derive_seed(int(noise_seed), "lung_ventilation", [i])  # fmt: skip
        k.append(run(seq, m, scanner, noise_seed=seed).kspace)
        share.append(pool(lung.float(), m))
        fresh = torch.where(lung, own / (air.rest_ml + own), 0.0)
        truth.append(pool(fresh, m) / share[-1].clamp_min(1e-6))
    record = {
        "simulated": "SIMULATED", "breaths": breaths, "lungs": asdict(air), "regions": [asdict(r) for r in regions], "patient": maps[0].record,
    }  # fmt: skip
    return VentilationSeries(torch.stack(k), times, period_s, torch.stack(share), torch.stack(truth), record)  # fmt: skip


def fractional_ventilation(series: VentilationSeries, regions: Sequence[Any] | None = None) -> list[float]:  # fmt: skip
    """``1 - S(full) / S(empty)`` of the mean lung signal in each of ``regions``, bool ``(ny, nx)``, by default the right and the left half of the image. A voxel
    counts in a frame that has it wholly in the lung. The signal is fitted by its mean and one harmonic of the breath."""
    import torch

    k = torch.fft.ifftshift(series.kspace, dim=(-2, -1))
    image = torch.fft.fftshift(torch.fft.ifft2(k), dim=(-2, -1)).abs().square().sum(1).sqrt()
    if regions is None:
        half = torch.zeros_like(series.lung[0], dtype=torch.bool)
        half[:, : half.shape[1] // 2] = True
        regions = [half, ~half]
    inside = series.lung > 0.99
    t = torch.tensor(series.times_s, dtype=torch.float64, device=image.device)
    w = 2 * math.pi / series.period_s
    design = torch.stack([torch.ones_like(t), (w * t).cos(), (w * t).sin()], 1)
    out = []
    for r in regions:
        weight = inside & r
        count = weight.sum((1, 2))
        if not bool((count > 0).all()):
            raise ValueError("lung_ventilation: a region holds no whole voxel of lung in some frame")  # fmt: skip
        course = (image * weight).sum((1, 2)).double() / count
        # The density goes as one over the volume, which is the harmonic one.
        fit = torch.linalg.lstsq(design, (1 / course)[:, None]).solution[:, 0]
        swing = torch.hypot(fit[1], fit[2])
        out.append(1 - (fit[0] - swing) / (fit[0] + swing))
    return torch.stack(out).tolist()
