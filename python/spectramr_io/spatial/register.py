"""Rigid and affine registration: the transform that maximises the similarity of two volumes.

The volumes are compared at quasi-random points of the fixed grid, coarse to fine. Each level takes
quasi-Newton steps in millimetres (a rotation counts as the shift it causes at the head's edge). All
starts of the coarsest level run as one batch, and the loop makes no host decision, so it runs on
CUDA without waiting for the device.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io import dispatch
from spectramr_io.spatial.grid import Grid
from spectramr_io.spatial.matrices import as_matrix
from spectramr_io.spatial.sampling import sample, to_index
from spectramr_io.spatial.similarity import METRICS

__all__ = [
    "REGISTER",
    "Level",
    "Registration",
    "blurred",
    "register",
    "register_run",
    "scaled",
    "with_slope",
]

#: The op's row in ``coverage.TENSOR_OPS``.
REGISTER = "spatial:register"
KINDS = ("translation", "rigid", "affine")
_RADIUS = 80.0  # mm; turns a rotation or a stretch into the shift it causes at the head's edge
_OVERLAP = 0.25  # the least share of points that must land inside the moving volume


@dataclass(frozen=True)
class Level:
    """One resolution: the blur in mm, the number of points, and how many steps of at most ``step`` mm."""

    blur_mm: float
    points: int
    iterations: int
    step: float


LEVELS = (Level(4.0, 10_000, 40, 10.0), Level(2.0, 40_000, 25, 4.0), Level(0.0, 100_000, 25, 2.0))


@dataclass(frozen=True)
class Registration:
    """``matrix`` maps fixed to moving LPS points; ``similarity`` is the metric at the finest level
    (nats for mutual information) and ``overlap`` the share of points inside the moving volume."""

    matrix: np.ndarray
    similarity: float
    overlap: float


def _unit_points(n: int) -> np.ndarray:
    """``n`` points that fill the unit cube evenly and do not repeat a voxel lattice (R3)."""
    g = 1.2207440846057596
    return (0.5 + np.arange(1, n + 1)[:, None] * g ** -np.arange(1.0, 4.0)) % 1.0


def scaled(x: Any) -> Any:
    """``x`` clipped to its 0.5 and 99.5 percentiles and mapped to [0, 1]."""
    from spectramr_io.quantiles import percentile

    lo, hi = percentile(x, (0.5, 99.5)).to(x.dtype)
    return ((x - lo) / (hi - lo).clamp(min=1e-20)).clamp(0, 1)


def blurred(x: Any, grid: Grid, mm: float) -> tuple[Any, Grid]:
    """``x`` blurred by ``mm`` and the grid it is then on: the voxels a blur makes redundant are
    left out, which keeps at least one voxel per blur length."""
    if mm == 0:
        return x, grid
    sigmas = [mm / s if n > 1 else 0.0 for s, n in zip(grid.spacing, grid.size, strict=True)]
    out = dispatch.op("transform:gaussian_filter", x, sigmas=sigmas, mode="nearest")
    every = [max(1, int(s)) for s in sigmas]
    i, j, k = every
    out = out[::i, ::j, ::k].contiguous()
    return out, Grid(tuple(out.shape), grid.matrix @ np.diag([*every, 1.0]))


def with_slope(x: Any, grid: Grid) -> Any:
    """``x`` and its gradient per LPS mm as four channels ``(4, X, Y, Z)``."""
    import torch

    d = [
        torch.gradient(x, dim=a)[0] if n > 1 else torch.zeros_like(x)
        for a, n in enumerate(grid.size)
    ]
    back = torch.as_tensor(np.linalg.inv(grid.matrix[:3, :3]), dtype=x.dtype, device=x.device)
    return torch.cat((x[None], torch.einsum("axyz,ab->bxyz", torch.stack(d), back)))


def _mass_centre(x: Any, grid: Grid) -> np.ndarray:
    import torch

    total = x.double().sum().clamp(min=1e-20)
    at = [
        (x.double().sum([b for b in range(3) if b != a]) * torch.arange(n, device=x.device)).sum()
        for a, n in enumerate(grid.size)
    ]
    return grid.points((torch.stack(at) / total).cpu().numpy())


def _rotation(w: Any) -> Any:
    """Rotation matrices ``(B, 3, 3)`` of the rotation vectors ``w`` ``(B, 3)``."""
    import torch

    x, y, z = w.unbind(-1)
    o = torch.zeros_like(x)
    return torch.linalg.matrix_exp(torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).view(-1, 3, 3))


def _starts(kind: str, shifts: list[np.ndarray], device: Any) -> tuple[Any, Any]:
    """Every shift with no rotation and, unless only a translation is wanted, 20 degrees about each
    axis both ways."""
    import torch

    turns = np.zeros((1, 3))
    if kind != "translation":
        turns = np.concatenate((turns, *(np.eye(3) * s * np.pi / 9 for s in (1, -1))))
    w = torch.as_tensor(np.tile(turns, (len(shifts), 1)), device=device)
    return _rotation(w), torch.as_tensor(np.repeat(shifts, len(turns), 0), device=device)


def _slope(kind: str, metric: Any, p: Any, moving: Any, to: Any, a: Any, t: Any) -> tuple[Any, ...]:
    """The similarity of each start's ``x -> a x + t``, its slope ``(B, 12)`` with a turn or stretch
    (as mm at the head's edge) and a shift, and the overlap. Too little overlap scores ``-inf``."""
    import torch

    q = torch.einsum("bij,nj->bni", a.float(), p)
    got, inside = sample(moving, to(q + t[:, None].float()))
    value, rate = metric(got[0], inside)
    share = inside.double().mean(1)
    pull = rate[..., None] * got[1:].permute(1, 2, 0)
    g = torch.einsum("bni,bnj->bij", pull, q).double() / _RADIUS
    if kind == "translation":
        g = torch.zeros_like(g)
    elif kind == "rigid":
        g = (g - g.transpose(1, 2)) / 2  # the part that turns
    g = torch.cat((g.flatten(1), pull.double().sum(1)), 1)
    return torch.where(share >= _OVERLAP, value.double(), -torch.inf), g, share


def _climb(kind: str, metric: Any, level: Level, p: Any, moving: Any, to: Any,
           a: Any, t: Any) -> tuple[Any, ...]:  # fmt: skip
    """``level.iterations`` BFGS steps of each start's ``x -> a x + t`` (``(B, 3, 3)`` and
    ``(B, 3)``). A step that does not raise the similarity is undone and the longest step allowed is
    halved. Returns ``(a, t, value, overlap)``."""
    import torch

    def pick(yes: Any, new: tuple[Any, ...], old: tuple[Any, ...]) -> tuple[Any, ...]:
        return tuple(
            torch.where(yes.view(-1, *[1] * (x.ndim - 1)), x, y)
            for x, y in zip(new, old, strict=True)
        )

    value, g, share = _slope(kind, metric, p, moving, to, a, t)
    now = (a, t, value, share, g)
    eye = torch.eye(12, dtype=torch.float64, device=a.device).expand(len(a), 12, 12)
    longest = torch.full_like(value, level.step)
    h = eye * (level.step / g.norm(dim=1).clamp(min=1e-30))[:, None, None]
    for _ in range(level.iterations):
        a, t, value, _, g = now
        move = torch.einsum("bij,bj->bi", h, g)
        move = move * (longest / move.norm(dim=1).clamp(min=1e-30)).clamp(max=1)[:, None]
        turn = torch.linalg.matrix_exp(move[:, :9].view(-1, 3, 3) / _RADIUS)
        a, t = turn @ a, t + move[:, 9:]
        value, new, share = _slope(kind, metric, p, moving, to, a, t)
        bend = g - new
        along = (move * bend).sum(1)
        r = 1 / along.clamp(min=1e-30)
        side = eye - r[:, None, None] * move[:, :, None] * bend[:, None]
        update = (
            side @ h @ side.transpose(1, 2) + r[:, None, None] * move[:, :, None] * move[:, None]
        )
        curved = along > 1e-10 * move.norm(dim=1) * bend.norm(dim=1)
        (h,) = pick(curved & torch.isfinite(value), (update,), (h,))
        better = value > now[2]
        now = pick(better, (a, t, value, share, new), now)
        longest = torch.where(better, (longest * 1.5).clamp(max=level.step), longest / 2)
    return now[:4]


def register_run(
    fixed: Any, moving: Any, *, fixed_grid: Grid, moving_grid: Grid, kind: str, metric: str,
    initial: Any, levels: tuple[Level, ...], fixed_mask: Any = None,
    frame: tuple[int, int] | None = None,
) -> Registration:  # fmt: skip
    """The entry of ``spatial:register`` on both backends: torch on the volumes' device."""
    import torch

    f, m = fixed.detach().float(), moving.detach().float()
    if metric == "mutual_information":
        f, m = scaled(f), scaled(m)
    centre = fixed_grid.centre
    if initial is not None:  # x -> a (x - centre) + t about the fixed centre
        t0 = as_matrix(initial)
        a = torch.as_tensor(t0[None, :3, :3], device=f.device)
        t = torch.as_tensor((t0[:3, :3] @ centre + t0[:3, 3])[None], device=f.device)
    else:
        low, high = f - f.min(), m - m.min()
        by_mass = _mass_centre(high, moving_grid) - _mass_centre(low, fixed_grid) + centre
        a, t = _starts(kind, [moving_grid.centre, by_mass], f.device)
    # Positions are kept relative to the two centres: float32 then holds them to under 1e-4 mm.
    away = moving_grid.centre
    t = t - torch.as_tensor(away, device=f.device)
    value = share = None
    for level in levels:
        unit = _unit_points(level.points) * np.array(fixed_grid.size) - 0.5
        p = torch.as_tensor(fixed_grid.points(unit) - centre, dtype=torch.float32, device=f.device)
        if fixed_mask is not None:
            at = to_index(p, fixed_grid, np.eye(4), centre)
            p = p[sample(fixed_mask[None].float(), at, mode="nearest")[0][0] > 0.5]
            if not len(p):
                raise ValueError(f"{REGISTER}: fixed_mask holds no point")
        thin, thin_grid = blurred(f, fixed_grid, level.blur_mm)
        val = sample(thin[None], to_index(p, thin_grid, np.eye(4), centre))[0][0]
        vol, grid = blurred(m, moving_grid, level.blur_mm)
        vol = with_slope(vol, grid)

        def to(q: Any, grid: Grid = grid) -> Any:
            return to_index(q, grid, np.eye(4), away)

        a, t, value, share = _climb(kind, METRICS[metric](val), level, p, vol, to, a, t)
        top = value.argmax()[None]
        a, t, value, share = a[top], t[top], value[top], share[top]
        if not torch.isfinite(value):  # one host read per level
            raise ValueError(
                f"{REGISTER}: fewer than {_OVERLAP:.0%} of the points overlap; give initial="
            )
    flat = torch.cat((a.flatten(), t.flatten(), value, share)).cpu().numpy()
    out = np.eye(4)
    out[:3, :3] = flat[:9].reshape(3, 3)
    out[:3, 3] = flat[9:12] + away - out[:3, :3] @ centre
    return Registration(out, float(flat[12]), float(flat[13]))


def register(
    fixed: Any,
    fixed_grid: Grid,
    moving: Any,
    moving_grid: Grid,
    *,
    kind: str = "rigid",
    metric: str = "mutual_information",
    initial: Any = None,
    levels: tuple[Level, ...] = LEVELS,
    fixed_mask: Any = None,
) -> Registration:
    """The ``kind`` (``translation``, ``rigid`` or ``affine``) transform that lays ``moving`` over
    ``fixed``, two real volumes ``(X, Y, Z)`` on one device.

    ``mutual_information`` compares images of any two contrasts; ``mean_squares`` needs one contrast
    and matched intensities. ``initial`` is a first guess; without it the search starts from both
    the volume centres and the centres of mass, each with rotations of 0 and 20 degrees. An affine
    is best started from a rigid result. ``fixed_mask`` compares the images only inside it; the
    points of each level are those that fall in the mask. Resample with
    ``resample_to(moving, moving_grid, fixed_grid, result.matrix)``.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {tuple(METRICS)}, got {metric!r}")
    if not levels:
        raise ValueError("levels must hold at least one Level")
    fixed_grid.check(fixed, "fixed", one=True)
    moving_grid.check(moving, "moving", one=True)
    if fixed_mask is not None:
        fixed_grid.check(fixed_mask.float(), "fixed_mask", one=True)
    return dispatch.op(
        REGISTER, fixed, moving, fixed_grid=fixed_grid, moving_grid=moving_grid, kind=kind,
        metric=metric, initial=initial, levels=tuple(levels), fixed_mask=fixed_mask,
    )  # fmt: skip
