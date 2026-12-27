"""Streamlines through peak directions (deterministic) or a fibre orientation distribution
(probabilistic: the direction of each step is drawn in proportion to the distribution inside the
turning cone, as iFOD1 of Tournier, Calamante & Connelly, Proc. ISMRM 2010, p. 1670).

Positions are voxel indices. Directions are in LPS patient axes, the frame of ``spatial.Grid``:
peaks and distributions come from ``bvecs`` given in LPS (``fsl_to_lps`` converts FSL's)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from spectramr_io.diffusion.sphere import degree_of, harmonics, hemisphere
from spectramr_io.dispatch import exact_products
from spectramr_io.spatial.grid import Grid

TRACK = "diffusion:track"
TRACK_FOD = "diffusion:track_fod"
#: Seeds followed at once, and directions a probabilistic step is drawn from (twice this).
SEEDS_AT_ONCE, DIRECTIONS = 4096, 362


def track(
    peaks: Any, seeds: Any, grid: Grid, *, step: float | None = None, max_angle: float = 45.0,
    cutoff: float = 0.1, mask: Any = None, min_length: float = 0.0, max_length: float = 250.0,
) -> tuple[Any, Any]:  # fmt: skip
    """Deterministic streamlines through ``peaks (count, 3, X, Y, Z)``, vectors in LPS, from
    ``seeds (N, 3)`` voxel indices.

    Each step follows, at the eight voxels around the point, the peak closest to the current
    direction, weighted trilinearly; it stops outside the volume or ``mask``, where no peak above
    ``cutoff`` lies within ``max_angle`` degrees, or at ``max_length`` mm. ``step`` mm defaults to
    half the smallest voxel. Returns ``points (P, 3)`` (voxel indices) and ``lengths (S,)``, the
    streamlines at least ``min_length`` mm long, one after another."""
    from spectramr_io import dispatch

    return dispatch.op(
        TRACK, peaks, seeds, grid=grid, step=step, max_angle=float(max_angle),
        cutoff=float(cutoff), mask=mask, min_length=float(min_length),
        max_length=float(max_length),
    )  # fmt: skip


def track_fod(
    fod: Any, seeds: Any, grid: Grid, *, seed: int, step: float | None = None,
    max_angle: float = 45.0, cutoff: float = 0.1, mask: Any = None, min_length: float = 0.0,
    max_length: float = 250.0,
) -> tuple[Any, Any]:  # fmt: skip
    """Probabilistic streamlines through harmonic coefficients ``fod (n, X, Y, Z)`` in LPS, as
    :func:`~spectramr_io.diffusion.csd` returns them from LPS ``bvecs``; ``seed`` fixes the draws, the same on CPU
    and CUDA up to the rounding of each backend. Otherwise as :func:`track`; repeat a seed point
    for more streamlines from it."""
    from spectramr_io import dispatch

    return dispatch.op(
        TRACK_FOD, fod, seeds, grid=grid, seed=int(seed), step=step, max_angle=float(max_angle),
        cutoff=float(cutoff), mask=mask, min_length=float(min_length),
        max_length=float(max_length),
    )  # fmt: skip


def _nearest(at: Any, size: Any) -> Any:
    """The flat index ``(W,)`` of the voxel nearest to each point ``(W, 3)``."""
    import torch

    i = torch.minimum(at.round().long().clamp(min=0), size - 1)
    return (i[:, 0] * size[1] + i[:, 1]) * size[2] + i[:, 2]


def _offsets(device: Any) -> Any:
    """The eight corners ``(8, 3)`` of a voxel, 0 or 1 per axis."""
    import torch

    return torch.tensor([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], device=device)


def _corners(at: Any, size: Any, bits: Any) -> tuple[Any, Any]:
    """The flat indices ``(W, 8)`` and trilinear weights ``(W, 8)`` around points ``(W, 3)``."""
    import torch

    low = at.floor()
    frac = at - low
    low = low.long()
    corner = torch.minimum((low[:, None] + bits).clamp(min=0), size - 1)
    weight = torch.where(bits.bool(), frac[:, None], 1 - frac[:, None]).prod(-1)
    flat = (corner[..., 0] * size[1] + corner[..., 1]) * size[2] + corner[..., 2]
    return flat, weight


def _walk(
    choose: Any, start: Any, first: Any, inside: Any, to_index: Any, steps: int
) -> tuple[Any, Any]:
    """Follow ``choose(points, directions, rows, width)`` from ``start (W, 3)``: the points visited
    ``(W, steps, 3)`` after the start and how many of them are valid. ``rows`` are the walkers of the
    ``width`` still followed."""
    import torch

    w = len(start)
    path = torch.zeros(w, steps, 3, device=start.device)
    count = torch.zeros(w, dtype=torch.long, device=start.device)
    rows = torch.arange(w, device=start.device)
    p, v = start, first
    alive = (first != 0).any(1) & inside(start)
    with exact_products(p):
        for i in range(steps):
            if i % 8 == 0:
                living = alive.nonzero()[:, 0]
                if len(living) < len(rows):
                    rows, p, v, alive = rows[living], p[living], v[living], alive[living]
                if len(rows) == 0:
                    break
            new, ok = choose(p, v, rows, w)
            q = p + new @ to_index.T  # LPS direction to a step in voxel indices
            alive = alive & ok & inside(q)
            p = torch.where(alive[:, None], q, p)
            v = torch.where(alive[:, None], new, v)
            path[rows, i] = p
            count[rows] += alive
    return path, count


def _streamlines(
    op: str, field: Any, seeds: Any, grid: Grid, mask: Any, step: float | None,
    min_length: float, max_length: float, max_angle: float, start: Any, choose: Any,
) -> tuple[Any, Any]:  # fmt: skip
    """Both halves of every streamline, joined, batch by batch."""
    import torch

    device = field.device
    step = float(grid.spacing.min()) / 2 if step is None else float(step)
    if tuple(field.shape[-3:]) != grid.size:
        raise ValueError(f"{op}: the field is {tuple(field.shape[-3:])}, the grid {grid.size}")
    if not (
        step > 0 and 0 < max_angle < 90 and 0 <= min_length <= max_length and max_length >= step
    ):
        raise ValueError(
            f"{op}: needs step > 0, 0 < max_angle < 90 and 0 <= min_length <= max_length; got "
            f"step {step}, max_angle {max_angle}, lengths {min_length} to {max_length}"
        )
    points = torch.as_tensor(seeds).to(device).float()
    if points.dim() != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError(f"{op}: seeds must be (N, 3) voxel indices")
    size = torch.tensor(grid.size, device=device)
    to_index = torch.tensor(
        step * np.linalg.inv(grid.matrix[:3, :3]), dtype=torch.float32, device=device
    )
    keep = None
    if mask is not None:
        if tuple(mask.shape) != grid.size or mask.device != device:
            raise ValueError(f"{op}: mask must be {grid.size} on {device}")
        keep = mask.reshape(-1) != 0

    def inside(p: Any) -> Any:
        ok = ((p >= -0.5) & (p <= size - 0.5)).all(1)
        if keep is None:
            return ok
        return ok & keep[_nearest(p, size)]

    steps = math.floor(max_length / step)
    out, lengths = [], []
    for begin in range(0, len(points), SEEDS_AT_ONCE):
        here = points[begin : begin + SEEDS_AT_ONCE]
        first = start(here)
        halves = [
            _walk(choose, here, sign * first, inside, to_index, steps) for sign in (1.0, -1.0)
        ]
        (fwd, nf), (back, nb) = halves
        nb = torch.minimum(nb, steps - nf)  # max_length bounds the whole streamline
        line = torch.cat([back.flip(1), here[:, None], fwd], 1)
        column = torch.arange(2 * steps + 1, device=device)
        valid = (column >= steps - nb[:, None]) & (column <= steps + nf[:, None])
        long = ((nf + nb) * step >= min_length - 1e-6) & inside(here) & (first != 0).any(1)
        out.append(line[valid & long[:, None]])
        lengths.append((nf + nb + 1)[long])
    return torch.cat(out), torch.cat(lengths)


def track_run(
    peaks: Any, seeds: Any, *, grid: Grid, step: float | None, max_angle: float, cutoff: float,
    mask: Any, min_length: float, max_length: float, frame: tuple[int, int] | None = None,
) -> tuple[Any, Any]:  # fmt: skip
    """The entry of ``diffusion:track`` on both backends."""
    import torch

    if peaks.dim() != 5 or peaks.shape[1] != 3:
        raise ValueError(f"track: peaks must be (count, 3, X, Y, Z), got {tuple(peaks.shape)}")
    count = peaks.shape[0]
    table = peaks.float().reshape(count, 3, -1).permute(2, 0, 1)  # (voxels, count, 3)
    size = torch.tensor(grid.size, device=peaks.device)
    cosine = math.cos(math.radians(max_angle))
    bits = _offsets(peaks.device)

    def best(p: Any, v: Any, limit: float) -> tuple[Any, Any]:
        flat, weight = _corners(p, size, bits)
        here = table[flat]  # (W, 8, count, 3)
        height = here.norm(dim=-1)
        unit = here / height.clamp(min=1e-12)[..., None]
        dot = (unit * v[:, None, None]).sum(-1)
        score = torch.where(height > cutoff, dot.abs(), -1.0)
        score, pick = score.max(2)
        chosen = torch.gather(unit, 2, pick[..., None, None].expand(-1, -1, 1, 3))[:, :, 0]
        signed = torch.gather(dot, 2, pick[..., None])[..., 0]
        weight = torch.where(score >= limit, weight, 0.0)
        total = (chosen * torch.where(signed < 0, -weight, weight)[..., None]).sum(1)
        norm = total.norm(dim=1, keepdim=True)
        ok = (weight.sum(1) >= 0.5) & (norm[:, 0] > 1e-6)
        return total / norm.clamp(min=1e-6), ok

    def start(p: Any) -> Any:
        # The largest peak of the nearest voxel, then interpolated as a step would be.
        main = table[_nearest(p, size), 0]
        height = main.norm(dim=1, keepdim=True)
        unit = main / height.clamp(min=1e-12)
        direction, ok = best(p, unit, cosine)
        return torch.where((ok & (height[:, 0] > cutoff))[:, None], direction, 0.0)

    def choose(p: Any, v: Any, rows: Any, width: int) -> tuple[Any, Any]:
        direction, ok = best(p, v, cosine)
        return direction, ok & ((direction * v).sum(1) >= cosine)

    return _streamlines(
        "track", peaks, seeds, grid, mask, step, min_length, max_length, max_angle, start, choose
    )


def track_fod_run(
    fod: Any, seeds: Any, *, grid: Grid, seed: int, step: float | None, max_angle: float,
    cutoff: float, mask: Any, min_length: float, max_length: float,
    frame: tuple[int, int] | None = None,
) -> tuple[Any, Any]:  # fmt: skip
    """The entry of ``diffusion:track_fod`` on both backends."""
    import torch

    n = fod.shape[0]
    lmax = degree_of(n) if fod.dim() == 4 else None
    if lmax is None:
        raise ValueError(
            f"track_fod: fod must be (n, X, Y, Z) even harmonics, got {tuple(fod.shape)}"
        )
    device = fod.device
    table = torch.nan_to_num(fod.float()).reshape(n, -1).T
    size = torch.tensor(grid.size, device=device)
    half = torch.as_tensor(hemisphere(DIRECTIONS), dtype=torch.float32, device=device)
    basis = harmonics(half, lmax).float()
    basis = torch.cat([basis, basis])  # even: f(-d) = f(d)
    sphere = torch.cat([half, -half])
    cosine = math.cos(math.radians(max_angle))
    bits = _offsets(device)
    # Drawn on the host so that CPU and CUDA use the same numbers.
    generator = torch.Generator().manual_seed(seed)

    def draw(p: Any, v: Any, u: Any) -> tuple[Any, Any]:
        flat, weight = _corners(p, size, bits)
        coef = (table[flat] * weight[..., None]).sum(1)
        with exact_products(p):
            amp = coef @ basis.T
            allowed = amp > cutoff if v is None else (v @ sphere.T >= cosine) & (amp > cutoff)
        amp = torch.where(allowed, amp, 0.0)
        total = amp.cumsum(1)
        at = torch.searchsorted(total, (u * total[:, -1])[:, None], right=True)[:, 0]
        return sphere[at.clamp(max=len(sphere) - 1)], total[:, -1] > 0

    def start(p: Any) -> Any:
        u = torch.rand(len(p), generator=generator).to(device)
        direction, ok = draw(p, None, u)
        return torch.where(ok[:, None], direction, 0.0)

    def choose(p: Any, v: Any, rows: Any, width: int) -> tuple[Any, Any]:
        # The full width is drawn, so a walker's numbers do not depend on who else is alive.
        u = torch.rand(width, generator=generator).to(device)[rows]
        return draw(p, v, u)

    return _streamlines(
        "track_fod", fod, seeds, grid, mask, step, min_length, max_length, max_angle, start, choose
    )
