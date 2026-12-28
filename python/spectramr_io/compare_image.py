"""Figures of an image that a real scan and its simulation are held against each other with: contrast,
ghosts, distribution, spectrum and phase. Shapes and places are in ``compare_geometry``.

The same function goes over both images, so a bias of the figure falls on both. Images are ``(y, x)``;
labels are an input, nothing here segments. CPU and CUDA follow the image; results are host numbers.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import accumulate
from typing import Any

from spectramr_io.quantiles import percentile
from spectramr_io.spatial.labels import label_runs, run_median

__all__ = [
    "PhaseFigures",
    "contrast_deviation",
    "ghost_level",
    "histogram_distance",
    "phase_figures",
    "region_medians",
    "spectrum_bands",
]


def _checked(op: str, image: Any, mask: Any) -> None:
    import torch

    if image.ndim != 2 or mask.shape != image.shape:
        raise ValueError(f"{op}: image and mask must be (y, x) of one shape")
    if mask.dtype != torch.bool or not bool(mask.any()):
        raise ValueError(f"{op}: the mask must be bool and hold a pixel")


def region_medians(image: Any, labels: Any) -> dict[int, float]:
    """The median magnitude of each label but 0."""
    import torch

    if labels.shape != image.shape or not bool((labels > 0).any()):
        raise ValueError("region_medians: labels must have the image's shape and name a region")
    rows, x = label_runs(labels, image.abs())
    ends = list(accumulate((n for _, n in rows), initial=0))
    middles = torch.stack(
        [run_median(x, start, n) for start, (_, n) in zip(ends, rows, strict=False)]
    )
    pairs = zip(rows, middles.tolist(), strict=True)
    return {int(value): median for (value, _), median in pairs if value}


def contrast_deviation(
    real: Mapping[int, float], simulated: Mapping[int, float]
) -> tuple[dict[int, float], float]:
    """``({region: deviation}, rms)``: how far each simulated signal lies from the real one, as
    ``simulated / real - 1`` after one common gain. The gain is the geometric mean of the ratios, so
    it hides one number: with ``n`` regions there are ``n - 1`` tests."""
    if set(real) != set(simulated) or len(real) < 2:
        raise ValueError("contrast_deviation: need the same two or more regions in both")
    if not all(math.isfinite(v) and v > 0 for m in (real, simulated) for v in m.values()):
        raise ValueError("contrast_deviation: every signal must be positive")
    logs = {k: math.log(simulated[k] / real[k]) for k in real}
    gain = sum(logs.values()) / len(logs)
    out = {k: math.exp(v - gain) - 1.0 for k, v in logs.items()}
    return out, math.sqrt(sum(v * v for v in out.values()) / len(out))


def ghost_level(image: Any, mask: Any, *, axis: int, background: Any = None) -> float:
    """The half-field-of-view ghost along ``axis`` (the phase encoding), over the object ``mask``: the root
    mean square of the object moved by half the field where it does not cover the object, with the power of
    the rest of the background taken off. 0 where the ghost region is no brighter than that.
    ``background`` (bool) limits what counts as the rest; give it where other artefacts lie."""
    import torch

    _checked("ghost_level", image, mask)
    n = image.shape[axis]
    ghost_at = torch.roll(mask, n // 2, axis)
    moved, rest = ghost_at & ~mask, ~(ghost_at | mask)
    if background is not None:
        rest = rest & background
    if min(int(moved.sum()), int(rest.sum())) < 16:
        raise ValueError("ghost_level: the object fills the field: no free ghost or background")
    power = image.abs().double().square()
    ghost = power[moved].mean() - power[rest].mean()
    return float((ghost.clamp_min(0.0) / power[mask].mean()).sqrt())


def histogram_distance(first: Any, second: Any, *, points: int = 199) -> float:
    """How far two samples of intensities lie apart after each is divided by its median: the mean gap of
    their quantiles from 0.5 to 99.5 percent (Wasserstein-1, trimmed). 0.05 is 5 percent of the median."""
    import torch

    at = torch.linspace(0.5, 99.5, points).tolist()
    scaled = []
    for values in (first, second):
        q = percentile(values.abs().double().flatten(), [*at, 50.0])
        if not bool(q[-1] > 0):
            raise ValueError("histogram_distance: a sample has no positive median")
        scaled.append(q[:-1] / q[-1])
    return float((scaled[0] - scaled[1].to(scaled[0])).abs().mean())


def _frequency(image: Any, field: tuple[float, float]) -> Any:
    """The size of the spatial frequency of each sample of ``fft2(image)``, in cycles per unit of ``field``."""
    import torch

    y, x = (
        torch.fft.fftfreq(n, f / n, dtype=torch.float64, device=image.device)
        for n, f in zip(image.shape, field, strict=True)
    )
    return torch.hypot(y[:, None], x[None])


def spectrum_bands(
    image: Any, *, noise_std: float = 0.0, bands: int = 8, field_mm: tuple[float, float]
) -> tuple[list[float], list[float]]:
    """``(centres, share)``: the energy of ``image`` in rings of spatial frequency, in cycles/mm up to the
    smaller Nyquist frequency, over all energy but the innermost ring's. ``noise_std`` per
    component of the image is taken off. A blurred image has less in the outer rings; a share below 0
    says that the noise was overstated. The rings are of k-space, so the two images need one ``field_mm``."""
    import torch

    ny, nx = image.shape
    k = torch.fft.fft2(image.to(torch.complex128), norm="ortho")
    radius = _frequency(image, field_mm)
    top = min(ny / field_mm[0], nx / field_mm[1]) / 2.0
    ring = (radius / top * bands).long().flatten().clamp_max(bands)  # the last holds the corners
    power = k.abs().square().flatten() - (2.0 if image.is_complex() else 1.0) * noise_std**2
    total = torch.bincount(ring, weights=power, minlength=bands + 1)[:bands]
    share = total / total[1:].sum()
    return [(i + 0.5) * top / bands for i in range(bands)], share.tolist()


@dataclass(frozen=True)
class PhaseFigures:
    """``imaginary`` is the share of the energy left in the imaginary part after the best constant phase is
    taken off: 0 for a real image, 0.5 for one whose phase has no preference. ``slope`` is the root mean
    square of the phase step per mm along y and x (rad/mm), ``rough`` the circular std in rad about
    the smooth phase, that of the image blurred to the lowest 8 cycles per field, weighted by the signal."""

    imaginary: float
    slope: tuple[float, float]
    rough: float


def phase_figures(image: Any, mask: Any, *, pixel_mm: tuple[float, float]) -> PhaseFigures:
    """The phase of a complex ``image`` in ``mask``. Coils must be combined with their phase, or give one
    coil: a root sum of squares has none. The steps are taken between neighbours, so a phase that turns by
    more than half a cycle per pixel is folded; noise adds to ``slope`` and ``rough``."""
    import torch

    _checked("phase_figures", image, mask)
    if not image.is_complex():
        raise ValueError("phase_figures: the image must be complex")
    z = torch.where(mask, image.to(torch.complex128), 0.0)
    energy = z.abs().square().sum()
    # max over t of the energy of Re(z e^-it) is (E + |sum z^2|) / 2.
    imaginary = 0.5 * (1.0 - (z * z).sum().abs() / energy)
    steps = []
    for axis, mm in enumerate(pixel_mm):
        n = z.shape[axis]
        pair = z.narrow(axis, 1, n - 1) * z.narrow(axis, 0, n - 1).conj()
        weight = pair.abs()
        mean = (pair.angle().square() * weight).sum() / weight.sum().clamp_min(1e-300)
        steps.append(mean.sqrt() / mm)
    rough = _rough(z)
    numbers = torch.stack([imaginary, *steps, rough]).tolist()
    return PhaseFigures(numbers[0], (numbers[1], numbers[2]), numbers[3])


def _rough(z: Any) -> Any:
    """The circular std of the phase of ``z`` about that of ``z`` blurred by a Gaussian of 8 cycles per field."""
    import torch

    low = torch.exp(-_frequency(z, (1.0, 1.0)).square() / (2.0 * 8.0**2))
    smooth = torch.fft.ifft2(torch.fft.fft2(z) * low)
    left = (z * smooth.conj() / smooth.abs().clamp_min(1e-300)).sum() / z.abs().sum()
    return (-2.0 * left.real.clamp(1e-12, 1.0).log()).sqrt()
