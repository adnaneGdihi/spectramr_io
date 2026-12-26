"""N4 bias field correction (Tustison et al., IEEE TMI 2010), after N3 (Sled et al., IEEE TMI 1998).

The field is multiplicative, so it is fitted to the logarithm of the image: the histogram of the
current estimate is sharpened by deconvolving a Gaussian, and a cubic B-spline (Lee et al., IEEE
TVCG 1997) is fitted to what the sharpening moved, on a finer mesh at each level.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from spectramr_io import dispatch
from spectramr_io.cleanup.bspline import basis, separable

__all__ = ["N4", "BiasCorrection", "n4", "n4_run"]

#: The op's row in ``coverage.TENSOR_OPS``.
N4 = "cleanup:n4"
_UNIT = 2**24  # histogram counts are integers, so their sum repeats on CUDA


@dataclass(frozen=True)
class BiasCorrection:
    """``image`` divided by ``field``; the field has geometric mean 1 over the mask."""

    image: Any
    field: Any


def _sharpened(x: Any, weight: Any, used: Any, bins: int, fwhm: float, noise: float) -> Any:
    """Each value of ``x`` replaced by the value expected once the blur of the field is removed from
    the histogram of the voxels in ``used``."""
    import torch

    low = torch.where(used, x, torch.inf).min()
    high = torch.where(used, x, -torch.inf).max()
    width = ((high - low) / (bins - 1)).double().clamp(min=1e-8)
    at = ((x - low).double() / width).clamp(0, bins - 1)
    left = at.floor().clamp(max=bins - 2).long()
    share = at - left
    count = torch.zeros(bins, dtype=torch.int64, device=x.device)
    for index, part in ((left, 1 - share), (left + 1, share)):
        count.scatter_add_(0, index.flatten(), (weight * part * _UNIT).round().long().flatten())
    size = 2 ** (math.ceil(math.log2(bins)) + 1)
    first = (size - bins) // 2
    histogram = torch.zeros(size, dtype=torch.float64, device=x.device)
    histogram[first : first + bins] = count.double() / _UNIT
    away = torch.arange(size, dtype=torch.float64, device=x.device)
    away = torch.minimum(away, size - away) * width
    blur = torch.exp(-4 * math.log(2) * (away / fwhm) ** 2)
    blur = torch.fft.rfft(blur / blur.sum())
    sharp = torch.fft.rfft(histogram) * blur.conj() / (blur.abs() ** 2 + noise)
    sharp = torch.fft.irfft(sharp, size).clamp(min=0)
    value = low.double() + (torch.arange(size, device=x.device) - first) * width
    top = torch.fft.irfft(torch.fft.rfft(value * sharp) * blur, size)
    under = torch.fft.irfft(torch.fft.rfft(sharp) * blur, size)
    seen = under > under.max() * 1e-9
    expected = torch.where(seen, top / torch.where(seen, under, 1.0), value)[first : first + bins]
    return (expected[left] * (1 - share) + expected[left + 1] * share).float()


def _positions(n: int, step: int, device: Any) -> Any:
    """The voxels of an axis the field is fitted on: every ``step``-th, at least four."""
    import torch

    step = min(step, max(1, n // 4))
    return torch.arange((step - 1) // 2, n, step, device=device)


def n4_run(
    image: Any, mask: Any, weights: Any, *, shrink: int, mesh: tuple[int, int, int],
    iterations: tuple[int, ...], tolerance: float, fwhm: float, noise: float, bins: int,
    frame: tuple[int, int] | None = None,
) -> BiasCorrection:  # fmt: skip
    """The entry of ``cleanup:n4`` on both backends: torch on the image's device."""
    import torch

    x = image.detach().float()
    used = x > 0 if mask is None else mask & (x > 0)
    weight = used.float() if weights is None else weights.float() * used
    used = used & (weight > 0)
    at = [_positions(n, shrink, x.device) for n in x.shape]
    pick = (at[0][:, None, None], at[1][None, :, None], at[2][None, None, :])
    used_s, weight_s = used[pick], weight[pick]
    inner = x[pick]
    enough = (weight_s > 0).sum() >= 8
    bad = ~torch.isfinite(x).all() | (weights is not None and ~(weights >= 0).all())
    flags = torch.stack((enough, bad)).tolist()  # one host read for both checks
    if flags[1]:
        raise ValueError(f"{N4}: the image must be finite and the weights finite and >= 0")
    if not flags[0]:
        raise ValueError(f"{N4}: fewer than 8 positive voxels of the mask to fit the field on")
    log = torch.where(used_s, inner, 1.0).log()
    weight_s = torch.where(used_s, weight_s, 0.0)
    fitted = torch.zeros_like(log)
    full = torch.zeros_like(x)
    for level, steps in enumerate(iterations):
        meshes = [m * 2**level if n > 1 else 1 for m, n in zip(mesh, x.shape, strict=True)]
        spots = [torch.arange(n, device=x.device) / max(n - 1, 1) for n in x.shape]
        near = [basis(s[i], m) for s, i, m in zip(spots, at, meshes, strict=True)]
        under = separable(weight_s, *(b.T**2 for b in near))
        rows = [(b**2).sum(1) for b in near]
        spread = rows[0][:, None, None] * rows[1][None, :, None] * rows[2][None, None, :]
        total = torch.zeros_like(under)
        for _ in range(steps):
            now = log - fitted
            moved = now - _sharpened(now, weight_s, used_s, bins, fwhm, noise)
            over = separable(weight_s * moved / spread, *(b.T**3 for b in near))
            control = torch.where(under > 1e-12, over / under.clamp(min=1e-12), 0.0)
            step = separable(control, *near)
            total += control
            fitted += step
            ratio = torch.where(used_s, step.exp(), 0.0)
            count = used_s.sum()
            mean = ratio.sum() / count
            deviation = torch.where(used_s, ratio - mean, 0.0)
            variation = (deviation.square().sum() / (count - 1)).sqrt() / mean
            if variation < tolerance:  # one host read per iteration
                break
        full += separable(total, *(basis(s, m) for s, m in zip(spots, meshes, strict=True)))
    full -= torch.where(used, full, 0.0).sum() / used.sum()
    field = full.exp()
    return BiasCorrection((image.detach() / field).to(image.dtype), field)


def n4(
    image: Any,
    mask: Any = None,
    weights: Any = None,
    *,
    shrink: int = 4,
    mesh: tuple[int, int, int] = (1, 1, 1),
    iterations: tuple[int, ...] = (50, 50, 50, 50),
    tolerance: float = 0.001,
    fwhm: float = 0.15,
    noise: float = 0.01,
    bins: int = 200,
) -> BiasCorrection:
    """Removes the smooth multiplicative bias field of a real magnitude volume ``(X, Y, Z)``.

    ``mask`` (boolean) says where the field is fitted, and ``weights`` (``>= 0``) how much each voxel
    counts; without a mask every positive voxel is used, background noise included, so give one of
    the head. The field is returned over the whole volume.

    ``iterations`` holds the most steps per level, each level doubling the ``mesh`` of the first;
    ``tolerance`` stops a level once the field changes by less; ``shrink`` fits on every
    ``shrink``-th voxel; ``fwhm`` (of the log field), ``noise`` (Wiener) and ``bins`` are those of
    the histogram sharpening.
    """
    if not image.is_floating_point() or image.ndim != 3:
        raise ValueError("image must be a real floating-point volume (X, Y, Z)")
    for name, other in (("mask", mask), ("weights", weights)):
        if other is not None and other.shape != image.shape:
            raise ValueError(
                f"{name} has shape {tuple(other.shape)}, the image {tuple(image.shape)}"
            )
    if mask is not None and mask.dtype.is_floating_point:
        raise ValueError("mask must be boolean")
    if shrink < 1 or len(mesh) != 3 or min(mesh) < 1 or bins < 8:
        raise ValueError("shrink and mesh must be at least 1 (three meshes), bins at least 8")
    if not iterations or min(iterations) < 0:
        raise ValueError(f"iterations must hold one count per level, got {iterations}")
    if not (tolerance >= 0 and fwhm > 0 and noise > 0):
        raise ValueError("tolerance must be >= 0, fwhm and noise positive")
    return dispatch.op(
        N4, image, None if mask is None else mask.bool(), weights, shrink=int(shrink),
        mesh=tuple(mesh), iterations=tuple(iterations), tolerance=float(tolerance),
        fwhm=float(fwhm), noise=float(noise), bins=int(bins),
    )  # fmt: skip
