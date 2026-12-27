"""Deformable registration: symmetric-forces Demons for one contrast, and greedy diffeomorphic steps on
the local correlation for two contrasts or two people.

The Demons update at a voxel is ITK's: ``2 s g / (|g|^2 + s^2 / K)`` with ``s`` the difference, ``g`` the sum
of both gradients and ``K`` the mean squared voxel size. The displacement is then smoothed. Unlike
ITK's filter it works coarse to fine and samples the moving image once, through the affine and the
displacement together.

The local-correlation step is greedy SyN's, one-sided (Avants et al. 2008): the force is smoothed,
scaled so that no voxel moves more than ``_STEP`` voxels, and composed with the displacement, which
keeps the map from folding.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from spectramr_io import dispatch
from spectramr_io.dispatch import exact_products
from spectramr_io.exact_gradient import exactly
from spectramr_io.spatial.grid import Grid
from spectramr_io.spatial.local_correlation import local_correlation
from spectramr_io.spatial.matrices import as_matrix
from spectramr_io.spatial.register import blurred, scaled, with_slope
from spectramr_io.spatial.sampling import sample, to_index, voxel_points

__all__ = [
    "DEFORM", "deform_run", "invert_displacement", "jacobian", "match_intensities",
    "register_deformable",
]  # fmt: skip

#: The op's row in ``coverage.TENSOR_OPS``.
DEFORM = "spatial:deform"
METRICS = ("mean_squares", "local_correlation")
_STEP = 0.25  # the longest local-correlation step, in voxels of the level
_ELASTIC = 0.7  # the blur of the whole displacement after a local-correlation step, in voxels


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
    iterations: tuple[int, ...], smoothing_mm: float, metric: str = "mean_squares",
    radius: int = 2, fixed_mask: Any = None, frame: tuple[int, int] | None = None,
) -> Any:  # fmt: skip
    """The entry of ``spatial:deform`` on both backends: torch on the volumes' device."""
    import torch

    f, m = fixed.detach().float(), moving.detach().float()
    local = metric == "local_correlation"
    if local:
        f, m = scaled(f), scaled(m)
    c = fixed_grid.centre
    turn = torch.as_tensor(transform[:3, :3], dtype=torch.float32, device=f.device)
    voxel = float(fixed_grid.spacing.min())
    field, before = None, fixed_grid
    for level, steps in enumerate(iterations):
        blur = voxel * 2 ** (len(iterations) - 1 - level)
        blur = 0.0 if level == len(iterations) - 1 else blur
        lf, grid = blurred(f, fixed_grid, blur)
        lm, from_grid = blurred(m, moving_grid, blur)
        x = voxel_points(grid, f, c)
        if field is None:
            field = torch.zeros(3, *grid.size, dtype=torch.float32, device=f.device)
        else:
            field = sample(field, to_index(x, before, np.eye(4), c))[0]
        sigma = max(smoothing_mm, float(grid.spacing.min()) if blur else 0.0)
        if local:
            keep = 1.0
            if fixed_mask is not None:
                at = to_index(x, fixed_grid, np.eye(4), c)
                keep = sample(fixed_mask[None].float(), at, mode="nearest")[0][0]
            measure = local_correlation(lf, radius)
            longest = _STEP * float(grid.spacing.min())
            for _ in range(steps):
                at = to_index(x + field.movedim(0, -1), from_grid, transform, c)
                got, inside = sample(lm[None], at)
                force = measure(got[0])[1] * inside * keep * with_slope(got[0], grid)[1:]
                move = _smooth(force, grid, sigma)
                move = move * (longest / move.norm(dim=0).amax().clamp(min=1e-12))
                at = to_index(x + move.movedim(0, -1), grid, np.eye(4), c)
                field = move + sample(field, at)[0]
                field = _smooth(field, grid, _ELASTIC * float(grid.spacing.min()))
        else:
            lf, lm = with_slope(lf, grid), with_slope(lm, from_grid)
            k = float((grid.spacing**2).mean())
            with exact_products(f):
                for _ in range(steps):
                    at = to_index(x + field.movedim(0, -1), from_grid, transform, c)
                    got, inside = sample(lm, at)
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
    metric: str = "mean_squares",
    iterations: tuple[int, ...] = (100, 100, 50),
    smoothing_mm: float | None = None,
    radius: int = 2,
    fixed_mask: Any = None,
) -> Any:
    """The displacement ``(3, *fixed_grid.size)`` in LPS mm that lays ``moving`` over ``fixed``
    after ``transform``: ``moving(transform(x + d(x)))`` matches ``fixed(x)``.

    Both are real volumes ``(X, Y, Z)`` on one device. Register them with ``register`` first.
    ``mean_squares`` is Demons and needs one contrast: match the intensities with
    ``match_intensities``. ``local_correlation`` compares windows of ``2 radius + 1`` voxels, so the
    contrasts and the people may differ; ``fixed_mask`` then limits where its force acts.
    ``iterations`` holds the steps per level, coarsest first (each level halves the voxel size), and
    ``smoothing_mm`` the blur of the step (of the whole displacement for Demons): by default 2 mm for
    Demons and 3 of ``fixed``'s smallest voxels for the local correlation. Apply it with
    ``resample_to(moving, moving_grid, fixed_grid, transform, displacement=d)``.
    """
    if not iterations or min(iterations) < 0:
        raise ValueError(f"iterations must hold one count per level, got {iterations}")
    if smoothing_mm is None:
        local = metric == "local_correlation"
        smoothing_mm = 3 * float(fixed_grid.spacing.min()) if local else 2.0
    if not smoothing_mm > 0:
        raise ValueError(f"smoothing_mm must be positive, got {smoothing_mm}")
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
    if radius < 1:
        raise ValueError(f"radius must be at least 1, got {radius}")
    fixed_grid.check(fixed, "fixed", one=True)
    moving_grid.check(moving, "moving", one=True)
    if fixed_mask is not None:
        if metric != "local_correlation":
            raise ValueError("fixed_mask goes with metric='local_correlation'")
        fixed_grid.check(fixed_mask.float(), "fixed_mask", one=True)
    return dispatch.op(
        DEFORM, fixed, moving, fixed_grid=fixed_grid, moving_grid=moving_grid,
        transform=as_matrix(transform), iterations=tuple(iterations), smoothing_mm=smoothing_mm,
        metric=metric, radius=radius, fixed_mask=fixed_mask,
    )  # fmt: skip


def invert_displacement(displacement: Any, grid: Grid, *, iterations: int = 50) -> Any:
    """The displacement ``v`` on ``grid`` with ``(y + v(y)) + d(y + v(y)) = y``, by the fixed point
    ``v(y) = -d(y + v(y))`` (Chen et al., Medical Physics 2008), each step taken half way, which
    also converges where ``d`` stretches by more than one mm per mm."""
    grid.check(displacement, "displacement")
    if displacement.ndim != 4 or displacement.shape[0] != 3:
        raise ValueError(f"displacement must be (3, X, Y, Z), got {tuple(displacement.shape)}")
    if iterations < 1:
        raise ValueError(f"iterations must be at least 1, got {iterations}")
    c = grid.centre
    d = displacement.detach().float()
    y = voxel_points(grid, d, c)
    out = -d
    for _ in range(iterations):
        out = (out - sample(d, to_index(y + out.movedim(0, -1), grid, np.eye(4), c))[0]) / 2
    return out


def jacobian(displacement: Any, grid: Grid) -> Any:
    """The local volume change of ``x -> x + d(x)`` per voxel; zero or less where it folds."""
    import torch

    grid.check(displacement, "displacement")
    if min(grid.size) < 2:
        raise ValueError("the volume change needs at least two voxels along each axis")
    d = torch.stack([with_slope(c, grid)[1:] for c in displacement])  # d[i, j] = d d_i / d x_j
    eye = torch.eye(3, dtype=d.dtype, device=d.device)[:, :, None, None, None]
    return exactly(torch.linalg.det, (d + eye).permute(2, 3, 4, 0, 1))
