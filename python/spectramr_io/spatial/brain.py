"""Skull stripping without a trained network: the surface of Smith's brain extraction (BET, 2002).

A sphere of triangles grows from inside the head. Each vertex is pulled to its neighbours' mean and
pushed out while the line below it is as bright as brain. All vertices move together, so a step is
a few tensor operations on the volume's device.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np

from spectramr_io import dispatch
from spectramr_io.dispatch import exact_products
from spectramr_io.spatial.grid import Grid
from spectramr_io.spatial.mask_tools import _filled, _largest
from spectramr_io.spatial.sampling import sample

__all__ = ["BRAIN", "brain_mask", "brain_run", "sphere"]

#: The op's row in ``coverage.TENSOR_OPS``.
BRAIN = "spatial:brain"
_DEEP, _NEAR = 20, 10  # mm below a vertex searched for the darkest and the brightest value
_CROWN = 20.0  # cm^2 of head in a slab that counts as the top of the head


@cache
def sphere(splits: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(vertices (V, 3), triangles (T, 3), neighbours (V, 6), faces (V, 6))`` of a unit sphere: an
    icosahedron split ``splits`` times. The 12 vertices with five neighbours and faces hold the
    index one past the end in the sixth place."""
    g = (1 + 5**0.5) / 2
    v = [np.roll(p, r) for r in range(3) for p in ((0, a, b * g) for a in (-1, 1) for b in (-1, 1))]
    verts = np.array(v, dtype=np.float64) / np.hypot(1, g)
    near = np.linalg.norm(verts[:, None] - verts[None], axis=-1)
    edge = near[near > 1e-9].min() * 1.01
    tri = [
        (i, j, k) if np.linalg.det(verts[[i, j, k]]) > 0 else (i, k, j)
        for i in range(12) for j in range(i + 1, 12) for k in range(j + 1, 12)
        if max(near[i, j], near[j, k], near[i, k]) < edge
    ]  # fmt: skip
    tris = np.array(tri)
    for _ in range(splits):
        pairs = np.sort(np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]])), 1)
        once, at = np.unique(pairs, axis=0, return_inverse=True)
        mid = verts[once].mean(1)
        ab, bc, ca = at.reshape(3, -1) + len(verts)
        verts = np.concatenate((verts, mid / np.linalg.norm(mid, axis=1, keepdims=True)))
        a, b, c = tris.T
        tris = np.concatenate([np.stack(t, 1) for t in
                               ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])  # fmt: skip
    near_v: list[list[int]] = [[] for _ in verts]
    faces: list[list[int]] = [[] for _ in verts]
    for i, (a, b, c) in enumerate(tris.tolist()):
        for p, q in ((a, b), (b, c), (c, a)):  # each edge is met once in each direction
            near_v[p].append(q)
            faces[p].append(i)

    def table(rows: list[list[int]], end: int) -> np.ndarray:
        return np.array([[*r, end][:6] for r in rows])

    return verts, tris, table(near_v, len(verts)), table(faces, len(tris))


def _limits(x: Any) -> tuple[Any, Any, Any]:
    """BET's ``(t2, t98, t)``: the robust range and the value that splits head from air."""
    from spectramr_io.quantiles import percentile

    t2, t98 = percentile(x, (2.0, 98.0)).float()
    return t2, t98, t2 + 0.1 * (t98 - t2)


def _without_neck(x: Any, grid: Grid, height: float) -> Any:
    """``x`` with everything more than ``height`` mm below the top of the head set to air."""
    import torch

    t2, _, t = _limits(x)
    up = sum(
        torch.arange(n, device=x.device).view([-1 if a == b else 1 for b in range(3)])
        * float(grid.matrix[2, a])
        for a, n in enumerate(grid.size)
    )
    slab = max(2.0, float(np.abs(grid.matrix[2, :3]).max()))  # mm; no slab falls between slices
    at = ((up - up.min()) / slab).long().expand(x.shape)
    count = torch.bincount(at[x > t], minlength=int(at.max()) + 1)
    crown = (count * (float(np.prod(grid.spacing)) / slab / 100) > _CROWN).nonzero()
    if len(crown) == 0:
        return x
    top = up.min() + slab * (crown.max() + 1)
    return torch.where(up < top - height, t2, x)


def _levels(x: Any, voxel: float, at: Any) -> tuple[Any, ...]:
    """BET's intensities and first sphere: ``(t2, t98, t, tm, centre, radius)``."""
    import torch

    t2, t98, t = _limits(x)
    head = x > t
    mass = ((x.clamp(max=t98) - t2) * head).double()
    centre = torch.stack([(mass * a).sum() for a in at]) / mass.sum().clamp(min=1e-20)
    radius = (head.sum() * voxel * 3 / (4 * np.pi)) ** (1 / 3)
    r2 = sum((a - c) ** 2 for a, c in zip(at, centre, strict=True))
    inner = x[(r2 < radius**2) & (x > t2) & (x < t98)]
    if inner.numel() == 0:
        raise ValueError(f"{BRAIN}: the volume holds no head (it is constant or empty)")
    return t2, t98, t, inner.median(), centre.float(), radius.float()


def _sum_of(rows: Any, table: Any) -> Any:
    """The sum of ``rows`` over each vertex's ``table`` row; the index past the end adds zero. A
    gather, so the order of the sum is fixed on CUDA too."""
    import torch

    return torch.cat((rows, torch.zeros_like(rows[:1])))[table].sum(1)


def _evolve(x: Any, step: Any, v: Any, mesh: tuple[Any, ...], levels: tuple[Any, ...],
            threshold: float, smoothness: float, iterations: int) -> Any:  # fmt: skip
    """BET's surface after ``iterations`` moves of the vertices ``v`` (mm along the volume's axes)."""
    import torch

    tris, near, faces = mesh
    t2, _, t, tm = levels
    count = (near < len(v)).sum(1, keepdim=True)
    tight, loose = 1 / 3.33, 1 / 10  # curvature per mm
    mid, rate = (tight + loose) / 2, 6 / (tight - loose)
    depth = torch.arange(_DEEP + 1, dtype=torch.float32, device=x.device)[:, None, None]
    far = (torch.tensor(x.shape[1:], device=x.device) - 1) * step
    for _ in range(iterations):
        a, b, c = v[tris].unbind(1)
        n = _sum_of(torch.linalg.cross(b - a, c - a), faces)
        n = n / n.norm(dim=1, keepdim=True).clamp(min=1e-20)
        s = _sum_of(v, near) / count - v
        out = (s * n).sum(1, keepdim=True)
        length = (a - b).norm(dim=1).mean()
        bend = (1 + torch.tanh(rate * (smoothness * 2 * out.abs() / length**2 - mid))) / 2
        line, inside = sample(x, (v - depth * n) / step)
        line = torch.where(inside, line[0], t2)
        dark = torch.maximum(t2, torch.minimum(tm, line.min(0).values))
        bright = torch.minimum(tm, torch.maximum(t, line[: _NEAR + 1].max(0).values))
        limit = t2 + (bright - t2) * threshold
        push = 2 * (dark - limit) / (bright - t2).clamp(min=1e-20)
        v = v + (s - out * n) / 2 + bend * out * n + 0.05 * length * push[:, None] * n
        # Where a patch has turned inside out the push has no end, so the volume is the limit.
        v = torch.minimum(v.clamp(min=0), far)
    return v


def _filled_surface(v: Any, tris: Any, step: Any, size: tuple[int, ...]) -> Any:
    """The voxels on or inside the closed surface: every triangle is drawn as points less than half
    a voxel apart, then what the border cannot reach is filled."""
    import torch

    corners = v[tris] / step
    span = (corners - corners.roll(1, 1)).norm(dim=2).amax(1)
    top = torch.tensor(size, device=v.device) - 1
    out = torch.zeros(size, dtype=torch.bool, device=v.device)
    n, done, longest = 4, -1.0, float(span.max())
    with exact_products(v):
        while done < longest:  # by size, so one large triangle does not set the points of all
            some = corners[(span > done) & (span <= n / 2)]
            i, j = torch.meshgrid(*[torch.arange(n + 1, device=v.device)] * 2, indexing="ij")
            keep = i + j <= n
            i, j = i[keep] / n, j[keep] / n
            at = torch.einsum("pk,tkc->tpc", torch.stack((i, j, 1 - i - j), 1), some).reshape(-1, 3)
            at = torch.minimum(at.round().long().clamp(min=0), top)
            out[at[:, 0], at[:, 1], at[:, 2]] = True
            n, done = 2 * n, n / 2
    return _largest(_filled(out))


def brain_run(
    image: Any, *, grid: Grid, threshold: float, smoothness: float, iterations: int,
    height_mm: float | None, frame: tuple[int, int] | None = None,
) -> Any:  # fmt: skip
    """The entry of ``spatial:brain`` on both backends: torch on the volume's device."""
    import torch

    x = image.detach().float()
    if height_mm is not None:
        x = _without_neck(x, grid, height_mm)
    step = torch.as_tensor(np.array(grid.spacing), dtype=torch.float32, device=x.device)
    at = [
        torch.arange(n, device=x.device).view([-1 if a == b else 1 for b in range(3)]) * step[a]
        for a, n in enumerate(grid.size)
    ]
    *levels, centre, radius = _levels(x, float(np.prod(grid.spacing)), at)
    verts, tris, near, faces = sphere()
    v = torch.as_tensor(verts, dtype=torch.float32, device=x.device) * radius / 2 + centre
    mesh = tuple(torch.as_tensor(a, device=x.device) for a in (tris, near, faces))
    v = _evolve(x[None], step, v, mesh, tuple(levels), threshold, smoothness, iterations)
    return _filled_surface(v, mesh[0], step, grid.size)


def brain_mask(
    image: Any,
    grid: Grid,
    *,
    threshold: float = 0.5,
    smoothness: float = 2.0,
    iterations: int = 1000,
    height_mm: float | None = 150.0,
) -> Any:
    """The boolean brain mask of one real head volume ``(X, Y, Z)``, on its device.

    ``threshold`` in (0, 1) is BET's fractional intensity: smaller gives a larger mask.
    ``smoothness`` 1 is the paper's surface, which can fold where it leaks out of the skull and then
    changes with the last bit of the input; 2 bends less and is steady. What lies more than
    ``height_mm`` below the top of the head (by the grid's axes) counts as air, so that the surface
    does not run down the neck; ``None`` keeps it. Look at the mask before using it: thick slices, a
    dark scalp or a strong brightness gradient can mislead the surface, and there is no test for a
    surface that crosses itself.
    """
    grid.check(image, "image", one=True)
    if not 0 < threshold < 1 or not smoothness > 0 or iterations < 1:
        raise ValueError(
            f"threshold must be in (0, 1), smoothness and iterations positive; got {threshold}, "
            f"{smoothness}, {iterations}"
        )
    if height_mm is not None and not height_mm > 0:
        raise ValueError(f"height_mm must be positive or None, got {height_mm}")
    return dispatch.op(
        BRAIN, image, grid=grid, threshold=float(threshold), smoothness=float(smoothness),
        iterations=int(iterations), height_mm=None if height_mm is None else float(height_mm),
    )  # fmt: skip
