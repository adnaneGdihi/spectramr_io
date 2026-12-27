"""Gaussian smoothing of a series or a map by its full width at half maximum in millimetres."""

from __future__ import annotations

import math
from typing import Any

from spectramr_io import dispatch
from spectramr_io.spatial.grid import Grid

__all__ = ["smooth"]

_SIGMA = 1 / math.sqrt(8 * math.log(2))  # of a Gaussian of unit full width at half maximum


def smooth(x: Any, grid: Grid, fwhm_mm: float, *, mask: Any = None) -> Any:
    """``x (X, Y, Z)`` or ``(X, Y, Z, T)`` smoothed in space.

    With a boolean ``mask (X, Y, Z)`` each voxel becomes the weighted mean of the voxels inside the
    mask alone and those outside become 0, so nothing outside leaks in and the edge is not dimmed.
    Without one, the volume is continued by its border value.
    """
    if x.ndim not in (3, 4) or tuple(x.shape[:3]) != tuple(grid.size):
        raise ValueError(
            f"expected {tuple(grid.size)} voxels, with or without time, got {tuple(x.shape)}"
        )
    if not x.is_floating_point() or not (math.isfinite(fwhm_mm) and fwhm_mm > 0):
        raise ValueError(
            f"smooth needs a real tensor and a positive width, got {x.dtype}, {fwhm_mm}"
        )
    sigmas = [
        fwhm_mm * _SIGMA / s if n > 1 else 0.0 for s, n in zip(grid.spacing, grid.size, strict=True)
    ]
    time = [0.0] * (x.ndim - 3)

    def blur(y: Any, mode: str) -> Any:
        widths = sigmas + time[: y.ndim - 3]
        return dispatch.op("transform:gaussian_filter", y, sigmas=widths, mode=mode)

    if mask is None:
        return blur(x, "nearest")
    if str(mask.dtype) != "torch.bool" or mask.shape != x.shape[:3]:
        raise ValueError(f"mask must be boolean of shape {tuple(x.shape[:3])}")
    inside = mask if x.ndim == 3 else mask[..., None]
    weight = blur(mask.to(x.dtype), "constant").where(mask, 1.0)
    return blur(x * inside, "constant").div_(weight if x.ndim == 3 else weight[..., None]) * inside
