"""Places and edges of discs in an image, and the distortion that follows from them.

A quality phantom holds spheres of known place and size. :func:`find_discs` finds where a scan puts them,
to a fraction of a pixel, and how wide their edges are; :func:`distortion` splits the error of the places
into scale, shear and a rest. The same goes over a simulated image. Host numbers from CPU or CUDA images.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io.dispatch import exact_products
from spectramr_io.scanner_fields import positions

__all__ = ["Disc", "Distortion", "distortion", "find_discs"]


@dataclass(frozen=True)
class Disc:
    """``centre_mm`` ``(y, x)`` from the isocentre and ``radius_mm`` of the half-height contour;
    ``edge_mm`` the width of the edge from 10 to 90 percent, blur of the pixel included."""

    centre_mm: tuple[float, float]
    radius_mm: float
    edge_mm: float


def _model(p: Any, x: Any, y: Any) -> tuple[Any, Any]:
    """The blurred discs ``p`` ``(disc, 6)`` at the pixels and the slopes ``(disc, pixel, 6)``."""
    import torch

    inside, outside, cy, cx, r, width = (v[:, None] for v in p.unbind(-1))
    dy, dx = y - cy, x - cx
    away = torch.hypot(dx, dy)
    z = (away - r) / width
    step = 0.5 * torch.erfc(z / math.sqrt(2.0))
    edge = (inside - outside) * torch.exp(-0.5 * z * z) / (math.sqrt(2.0 * math.pi) * width)
    far = away.clamp_min(1e-12)  # the slope is 0 at the centre itself
    slopes = [step, 1.0 - step, edge * dy / far, edge * dx / far, edge, edge * z]
    return outside + (inside - outside) * step, torch.stack(slopes, dim=-1)


def _fit(p: Any, x: Any, y: Any, v: Any, used: Any, steps: int) -> tuple[Any, Any]:
    """Damped Gauss-Newton of all discs together, each with its own damping, on the pixels ``used``."""
    import torch

    def model(p: Any) -> tuple[Any, Any]:
        value, jac = _model(p, x, y)
        return torch.where(used, value, v), jac * used[..., None]

    value, jac = model(p)
    loss = (value - v).square().sum(-1)
    damp = torch.full_like(loss, 1e-3)
    for _ in range(steps):
        rest = v - value
        with exact_products(jac):
            normal, pull = jac.mT @ jac, jac.mT @ rest[..., None]
        ridge = torch.diag_embed(damp[:, None] * torch.diagonal(normal, dim1=-2, dim2=-1) + 1e-12)
        # solve_ex: no check on the host, and a disc without a solution stays where it is.
        step = torch.linalg.solve_ex(normal + ridge, pull[..., 0])[0].nan_to_num()
        trial = p + step
        trial = torch.cat([trial[:, :5], trial[:, 5:].abs().clamp_min(1e-3)], dim=1)
        moved, slope = model(trial)
        new = (moved - v).square().sum(-1)
        better = new < loss
        p = torch.where(better[:, None], trial, p)
        value = torch.where(better[:, None], moved, value)
        jac = torch.where(better[:, None, None], slope, jac)
        loss = torch.where(better, new, loss)
        damp = torch.where(better, damp * 0.3, damp * 5.0).clamp(1e-9, 1e6)
    return p, loss


def _patches(
    near_mm: Sequence[tuple[float, float]], window: float, pixel: tuple[float, float],
    matrix: tuple[int, int], device: Any,
) -> tuple[Any, Any]:  # fmt: skip
    """``(index, on)``, each ``(place, pixel)``: the box of pixels that holds the window about each place, as
    indices into the flat image, and which of them lie on the image."""
    import torch

    index, on = [], []
    for axis, (mm, n) in enumerate(zip(pixel, matrix, strict=True)):
        half = min(math.ceil(window / mm) + 1, n)
        middle = torch.tensor([round(p[axis] / mm) + n // 2 for p in near_mm], device=device)
        i = middle[:, None] + torch.arange(-half, half + 1, device=device)
        on.append((i >= 0) & (i < n))
        index.append(i.clamp(0, n - 1))
    rows, columns = index
    flat = rows[:, :, None] * matrix[1] + columns[:, None]
    return flat.flatten(1), (on[0][:, :, None] & on[1][:, None]).flatten(1)


def find_discs(
    image: Any,
    near_mm: Sequence[tuple[float, float]],
    radius_mm: float,
    *,
    fov_mm: tuple[float, float],
    window_mm: float | None = None,
    max_misfit: float = 0.2,
) -> list[Disc | None]:
    """The disc near each place of ``near_mm`` ``(y, x)``, brighter or darker than what is around it, or None
    where none is found. A disc of one level in surroundings of one level, blurred by a Gaussian, is
    fitted to the magnitude within ``window_mm`` (twice ``radius_mm``) of the place, so nothing else
    may lie in there. None is returned for a centre outside the window's half, a radius off by more than half, a root
    mean square misfit above ``max_misfit`` of the step between the levels, or a step below 1e-4 of the window's largest pixel."""
    import torch

    window = 2.0 * radius_mm if window_mm is None else float(window_mm)
    if not 0 < radius_mm < window:
        raise ValueError("find_discs: need 0 < radius_mm < window_mm")
    if not near_mm:
        return []
    size = image.abs().double()
    matrix = (int(size.shape[0]), int(size.shape[1]))
    x, y, _ = positions(matrix, matrix, fov_mm, device=size.device)
    each = fov_mm[0] / matrix[0], fov_mm[1] / matrix[1]
    pixel = max(each)
    near = torch.tensor(near_mm, dtype=torch.float64, device=size.device)
    index, on = _patches(near_mm, window, each, matrix, size.device)
    px, py, v = (t.flatten()[index] for t in (x, y, size))
    away = torch.hypot(py - near[:, :1], px - near[:, 1:])
    used = on & (away <= window)
    count = used.sum(1)
    if int(count.amin()) < 12:
        raise ValueError(
            "find_discs: fewer than 12 pixels in a window: too coarse or off the image"
        )
    v = torch.where(used, v, 0.0)
    v = v / v.amax(1, keepdim=True).clamp_min(1e-300)
    core, ring = used & (away < 0.5 * radius_mm), used & (away > 0.5 * (radius_mm + window))
    nearest = away.masked_fill(~used, math.inf).argmin(1, keepdim=True)
    core = core.scatter(1, nearest, True)
    mean = lambda m: (v * m).sum(1) / m.sum(1).clamp_min(1)  # noqa: E731
    start = torch.stack(
        [
            mean(core), mean(ring), near[:, 0], near[:, 1],
            torch.full_like(v[:, 0], radius_mm), torch.full_like(v[:, 0], 0.5 * pixel),
        ],
        dim=1,
    )  # fmt: skip
    p, loss = _fit(start, px, py, v, used, 40)
    step = (p[:, 0] - p[:, 1]).abs()
    misfit = (loss / count).sqrt() / step.clamp_min(1e-300)
    off = torch.hypot(p[:, 2] - near[:, 0], p[:, 3] - near[:, 1])
    good = (misfit < max_misfit) & (step > 1e-4) & (off < 0.5 * window)
    good &= (p[:, 4] / radius_mm - 1).abs() < 0.5
    width = 2.0 * 1.2815515655446004  # 10 to 90 percent of a Gaussian edge, over its sigma
    return [
        Disc((row[2], row[3]), row[4], width * row[5]) if ok else None
        for row, ok in zip(p.tolist(), good.tolist(), strict=True)
    ]


@dataclass(frozen=True)
class Distortion:
    """``scale`` along the axes (1 is true), ``shear`` of the axes in rad and the ``rotation_deg`` and
    ``shift_mm`` of how the phantom lies, which are no distortion. ``rest_mm`` is the root mean square of what an
    affine map does not explain and ``rest_max_mm`` its largest; ``raw_mm`` the root mean square error
    of the places after rotation and shift alone."""

    scale: tuple[float, ...]
    shear_rad: float
    rotation_deg: float
    shift_mm: tuple[float, ...]
    rest_mm: float
    rest_max_mm: float
    raw_mm: float


def distortion(found_mm: Any, true_mm: Any) -> Distortion:
    """Of ``found_mm`` against ``true_mm``, both ``(n, 2)`` or ``(n, 3)``, in one order. Needs more points than
    an affine map takes, or nothing is left to test. In 3-D ``shear_rad`` is the largest of the three and
    ``rotation_deg`` the angle about the common axis."""
    found, true = (np.asarray(a, dtype=np.float64) for a in (found_mm, true_mm))
    if found.shape != true.shape or found.ndim != 2 or found.shape[1] not in (2, 3):
        raise ValueError("distortion: need two (n, 2) or (n, 3) arrays of one shape")
    n, d = found.shape
    if n < d + 2:
        raise ValueError(f"distortion: {n} points leave nothing beside an affine map in {d}-D")
    shift = found.mean(0) - true.mean(0)
    a, b = true - true.mean(0), found - found.mean(0)
    if np.linalg.matrix_rank(a) < d:
        raise ValueError("distortion: the points lie on a line or a plane")
    linear = np.linalg.lstsq(a, b, rcond=None)[0].T
    rest = np.linalg.norm(b - np.dot(a, linear.T), axis=1)
    # linear = turn @ stretch, the stretch symmetric: what is left of a map without its rotation.
    u, _, vt = np.linalg.svd(linear)
    turn = _proper(u, vt)
    stretch = np.dot(turn.T, linear)
    moved = np.dot(a, _rigid(a, b).T)
    cosine = (np.trace(turn) - (1.0 if d == 3 else 0.0)) / 2.0
    return Distortion(
        scale=tuple(float(v) for v in np.diag(stretch)),
        shear_rad=float(2.0 * np.abs(stretch[~np.eye(d, dtype=bool)]).max()),
        rotation_deg=math.degrees(math.acos(min(1.0, max(-1.0, cosine)))),
        shift_mm=tuple(float(v) for v in shift),
        rest_mm=float(np.sqrt((rest**2).mean())),
        rest_max_mm=float(rest.max()),
        raw_mm=float(np.sqrt((np.linalg.norm(b - moved, axis=1) ** 2).mean())),
    )


def _rigid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The rotation that takes the centred points ``a`` nearest to ``b`` (Kabsch)."""
    u, _, vt = np.linalg.svd(np.dot(b.T, a))
    return _proper(u, vt)


def _proper(u: np.ndarray, vt: np.ndarray) -> np.ndarray:
    """``u vt`` without a mirror."""
    fix = np.diag([*[1.0] * (len(u) - 1), np.linalg.det(np.dot(u, vt))])
    return np.linalg.multi_dot([u, fix, vt])
