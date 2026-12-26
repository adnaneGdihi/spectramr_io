"""Deformable registration of two images of one contrast: symmetric-forces Demons.

The update at a voxel is ITK's: ``2 s g / (|g|^2 + s^2 / K)`` with ``s`` the difference, ``g`` the sum
of both gradients and ``K`` the mean squared voxel size. The displacement is then smoothed. Unlike
ITK's filter it works coarse to fine and samples the moving image once, through the affine and the
displacement together.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from spectramr_io import dispatch
from spectramr_io.spatial.grid import Grid
from spectramr_io.spatial.matrices import as_matrix
from spectramr_io.spatial.register import blurred, with_slope
from spectramr_io.spatial.sampling import sample, to_index, voxel_points

__all__ = ["DEFORM", "deform_run", "jacobian", "match_intensities", "register_deformable"]

#: The op's row in ``coverage.TENSOR_OPS``.
DEFORM = "spatial:deform"


def match_intensities(moving: Any, fixed: Any, *, points: int = 16) -> Any:
    """``moving`` with the intensity distribution of ``fixed``: a piecewise linear map through
    ``points`` quantiles of the values above each mean, as ITK's histogram matching."""
    import torch

    from spectramr_io.quantiles import percentile

    if points < 1:
        raise ValueError(f"points must be at least 1, got {points}")
    at = np.linspace(0, 100, points + 2)

    def knots(x: Any) -> Any:
        above = x[x >= x.mean()]
        return torch.cat((x.min().double()[None], percentile(above, at)))

    a, b = knots(moving.detach()), knots(fixed.detach())
    x = moving.detach().double()
    i = torch.searchsorted(a, x.contiguous(), right=True).clamp(1, len(a) - 1)
    rate = (x - a[i - 1]) / (a[i] - a[i - 1]).clamp(min=1e-30)
    return (b[i - 1] + rate.clamp(0, 1) * (b[i] - b[i - 1])).to(moving.dtype)


def _smooth(field: Any, grid: Grid, mm: float) -> Any:
    sigmas = [
        0.0,
        *(mm / s if n > 1 else 0.0 for s, n in zip(grid.spacing, grid.size, strict=True)),
    ]
    return dispatch.op("transform:gaussian_filter", field, sigmas=sigmas, mode="nearest")


def deform_run(
    fixed: Any, moving: Any, *, fixed_grid: Grid, moving_grid: Grid, transform: np.ndarray,
    iterations: tuple[int, ...], smoothing_mm: float, frame: tuple[int, int] | None = None,
) -> Any:  # fmt: skip
    """The entry of ``spatial:deform`` on both backends: torch on the volumes' device."""
    import torch

    f, m = fixed.detach().float(), moving.detach().float()
    c = fixed_grid.centre
    turn = torch.as_tensor(transform[:3, :3], dtype=torch.float32, device=f.device)
    voxel = float(fixed_grid.spacing.min())
    field, before = None, fixed_grid
    for level, steps in enumerate(iterations):
        blur = voxel * 2 ** (len(iterations) - 1 - level)
        blur = 0.0 if level == len(iterations) - 1 else blur
        lf, grid = blurred(f, fixed_grid, blur)
        lm, from_grid = blurred(m, moving_grid, blur)
        lf, lm = with_slope(lf, grid), with_slope(lm, from_grid)
        x = voxel_points(grid, f, c)
        if field is None:
            field = torch.zeros(3, *grid.size, dtype=torch.float32, device=f.device)
        else:
            field = sample(field, to_index(x, before, np.eye(4), c))[0]
        k = float((grid.spacing**2).mean())
        sigma = max(smoothing_mm, float(grid.spacing.min()) if blur else 0.0)
        for _ in range(steps):
            got, inside = sample(lm, to_index(x + field.movedim(0, -1), from_grid, transform, c))
            s = (lf[0] - got[0]) * inside
            g = lf[1:] + torch.einsum("axyz,ab->bxyz", got[1:], turn)
            size = (g * g).sum(0) + s * s / k
            field = field + torch.where(size > 1e-9, 2 * s / size.clamp(min=1e-9), 0) * g
            field = _smooth(field, grid, sigma)
        before = grid
    return field


def register_deformable(
    fixed: Any,
    fixed_grid: Grid,
    moving: Any,
    moving_grid: Grid,
    transform: Any = None,
    *,
    iterations: tuple[int, ...] = (100, 100, 50),
    smoothing_mm: float = 2.0,
) -> Any:
    """The displacement ``(3, *fixed_grid.size)`` in LPS mm that lays ``moving`` over ``fixed``
    after ``transform``: ``moving(transform(x + d(x)))`` matches ``fixed(x)``.

    Both are real volumes ``(X, Y, Z)`` of one contrast on one device. Register them with
    ``register`` first and match their intensities with ``match_intensities``; different contrasts
    are not supported. ``iterations`` holds the steps per level, coarsest first (each level halves
    the voxel size), and ``smoothing_mm`` the blur of the displacement after each step. Apply it with
    ``resample_to(moving, moving_grid, fixed_grid, transform, displacement=d)``.
    """
    if not iterations or min(iterations) < 0:
        raise ValueError(f"iterations must hold one count per level, got {iterations}")
    if not smoothing_mm > 0:
        raise ValueError(f"smoothing_mm must be positive, got {smoothing_mm}")
    fixed_grid.check(fixed, "fixed", one=True)
    moving_grid.check(moving, "moving", one=True)
    return dispatch.op(
        DEFORM, fixed, moving, fixed_grid=fixed_grid, moving_grid=moving_grid,
        transform=as_matrix(transform), iterations=tuple(iterations), smoothing_mm=smoothing_mm,
    )  # fmt: skip


def jacobian(displacement: Any, grid: Grid) -> Any:
    """The local volume change of ``x -> x + d(x)`` per voxel; zero or less where it folds."""
    import torch

    grid.check(displacement, "displacement")
    if min(grid.size) < 2:
        raise ValueError("the volume change needs at least two voxels along each axis")
    d = torch.stack([with_slope(c, grid)[1:] for c in displacement])  # d[i, j] = d d_i / d x_j
    eye = torch.eye(3, dtype=d.dtype, device=d.device)[:, :, None, None, None]
    return torch.linalg.det((d + eye).permute(2, 3, 4, 0, 1))
