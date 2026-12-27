"""Susceptibility distortion from a reversed phase-encode pair (Andersson, Skare and Ashburner,
NeuroImage 2003).

One field ``h``, in voxels along the phase-encode axis, makes both images agree once each is pulled
back and modulated by the Jacobian: ``up(y + h) (1 + h') = down(y - h) (1 - h')``. ``h`` is a cubic
B-spline fitted coarse to fine by damped Gauss-Newton steps with a bending penalty, each step solved
by conjugate gradients on matrix products.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from spectramr_io import dispatch
from spectramr_io.cleanup.bspline import basis, separable
from spectramr_io.dispatch import exact_products

__all__ = [
    "SUSCEPTIBILITY",
    "UNWARP",
    "Unwarped",
    "estimate_susceptibility",
    "susceptibility_run",
    "unwarp",
    "unwarp_run",
]

#: The ops' rows in ``coverage.TENSOR_OPS``.
SUSCEPTIBILITY = "cleanup:susceptibility"
UNWARP = "cleanup:unwarp"

#: ``(blur in voxels, knot spacing in voxels, steps)``, coarsest first.
LEVELS = ((4.0, 16.0, 15), (2.0, 8.0, 15), (1.0, 6.0, 10), (0.0, 4.0, 10))
_FLOOR = 0.1  # the least Jacobian a step may leave: below it the warp nearly folds


@dataclass(frozen=True)
class Unwarped:
    """``field`` in voxels along the phase-encode axis; ``up`` and ``down`` corrected by it and
    ``image`` their mean."""

    image: Any
    field: Any
    up: Any
    down: Any


def _sampled(x: Any, h: Any) -> tuple[Any, Any]:
    """``x`` and its derivative at ``y + h`` along the last axis, by cubic convolution (Keys, 1981)."""
    import torch

    n = x.shape[-1]
    at = (torch.arange(n, device=x.device, dtype=h.dtype) + h).clamp(0, n - 1)
    low = at.floor()
    f = at - low
    f2, f3 = f * f, f * f * f
    values = (-f3 + 2 * f2 - f, 3 * f3 - 5 * f2 + 2, -3 * f3 + 4 * f2 + f, f3 - f2)
    slopes = (-3 * f2 + 4 * f - 1, 9 * f2 - 10 * f, -9 * f2 + 8 * f + 1, 3 * f2 - 2 * f)
    value = rate = 0
    for offset, v, s in zip((-1, 0, 1, 2), values, slopes, strict=True):
        got = x.gather(-1, (low.long() + offset).clamp(0, n - 1).expand(x.shape))
        value, rate = value + 0.5 * v * got, rate + 0.5 * s * got
    return value, rate


def _slope(h: Any) -> Any:
    import torch

    return torch.gradient(h, dim=-1)[0]


def _warped(x: Any, h: Any) -> Any:
    """``x(y + h) (1 + h')``."""
    return _sampled(x, h)[0] * (1 + _slope(h))


def _penalty(c: Any, curves: list[Any]) -> Any:
    """The slope of half the summed squared second differences of the control points."""
    import torch

    out = torch.zeros_like(c)
    with exact_products(c):
        for axis, curve in enumerate(curves):
            out += torch.movedim(torch.movedim(c, axis, -1) @ curve, -1, axis)
    return out


def _fit(a: Any, b: Any, h: Any, mats: list[Any], smooth: float, steps: int) -> Any:
    """Control points of the field that lays the two images together, starting at ``h``."""
    import torch

    bx, by, bz = mats
    dz = torch.gradient(bz, dim=0)[0]
    curves = []
    with exact_products(h):
        for m in mats:
            second = torch.diff(torch.eye(m.shape[1], dtype=m.dtype, device=m.device), n=2, dim=0)
            curves.append(second.T @ second)
    c = separable(h, *(torch.linalg.pinv(m.double()).float() for m in mats))
    weight = smooth * h.numel() / c.numel()
    unit = h.numel() / c.numel()

    def look(c: Any) -> tuple[Any, ...]:
        h = separable(c, bx, by, bz)
        dh = separable(c, bx, by, dz)
        up, up_rate = _sampled(a, h)
        down, down_rate = _sampled(b, -h)
        r = up * (1 + dh) - down * (1 - dh)
        g = up_rate * (1 + dh) + down_rate * (1 - dh)
        cost = r.double().square().sum() + weight * (c * _penalty(c, curves)).double().sum()
        return cost, dh.abs().max(), r, g, up + down

    damping = 1e-3
    cost, _, r, g, s = look(c)
    for _ in range(steps):

        def back(v: Any) -> Any:
            return separable(g * v, bx.T, by.T, bz.T) + separable(s * v, bx.T, by.T, dz.T)

        def normal(v: Any) -> Any:
            moved = g * separable(v, bx, by, bz) + s * separable(v, bx, by, dz)
            return back(moved) + weight * _penalty(v, curves) + damping * unit * v

        x = torch.zeros_like(c)
        left = -(back(r) + weight * _penalty(c, curves))
        way = left.clone()
        size = left.square().sum()
        for _ in range(20):
            through = normal(way)
            alpha = size / (way * through).sum().clamp(min=1e-30)
            x, left = x + alpha * way, left - alpha * through
            new = left.square().sum()
            way = left + (new / size.clamp(min=1e-30)) * way
            size = new
        trial = look(c + x)
        gain, steepest = torch.stack((cost - trial[0], trial[1].double())).tolist()  # one read
        if gain > 0 and steepest < 1 - _FLOOR:
            c = c + x
            small = gain < 1e-4 * float(cost)
            cost, _, r, g, s = trial
            damping /= 3
            if small:
                break
        else:
            damping *= 4
    return c


def susceptibility_run(
    up: Any, down: Any, *, axis: int, levels: tuple[tuple[float, float, int], ...], smooth: float,
    frame: tuple[int, int] | None = None,
) -> Unwarped:  # fmt: skip
    """The entry of ``cleanup:susceptibility`` on both backends: torch on the images' device."""
    import torch

    from spectramr_io.quantiles import percentile

    raw_up, raw_down = (x.detach().float().movedim(axis, -1).contiguous() for x in (up, down))
    a, b = raw_up, raw_down
    top = percentile(torch.maximum(a, b), (99.0,)).to(a.dtype)[0]
    if not (torch.isfinite(a).all() & torch.isfinite(b).all() & (top > 0)):  # one host read
        raise ValueError(f"{SUSCEPTIBILITY}: the images must be finite and mostly non-negative")
    a, b = a / top, b / top
    h = torch.zeros_like(a)
    for blur, spacing, steps in levels:
        if blur:
            sigmas = [blur if n > 1 else 0.0 for n in a.shape]
            thin = [
                dispatch.op("transform:gaussian_filter", x, sigmas=sigmas, mode="nearest")
                for x in (a, b)
            ]
        else:
            thin = [a, b]
        mats = [
            basis(
                torch.arange(n, device=a.device) / max(n - 1, 1), max(1, round((n - 1) / spacing))
            )
            for n in a.shape
        ]
        h = separable(_fit(thin[0], thin[1], h, mats, smooth, steps), *mats)
    fixed_up, fixed_down = _warped(raw_up, h), _warped(raw_down, -h)
    out = (0.5 * (fixed_up + fixed_down), h, fixed_up, fixed_down)
    return Unwarped(*(x.movedim(-1, axis).contiguous() for x in out))


def unwarp_run(
    image: Any, field: Any, *, axis: int, polarity: int, frame: tuple[int, int] | None = None
) -> Any:
    """The entry of ``cleanup:unwarp`` on both backends."""
    x = image.detach().float().movedim(axis - 3, -1).contiguous()
    h = polarity * field.detach().float().movedim(axis, -1)
    return _warped(x, h).movedim(-1, axis - 3).contiguous().to(image.dtype)


def _check_axis(axis: int) -> None:
    if axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1 or 2 (the phase-encode voxel axis), got {axis!r}")


def estimate_susceptibility(
    up: Any,
    down: Any,
    *,
    axis: int,
    levels: tuple[tuple[float, float, int], ...] = LEVELS,
    smooth: float = 0.02,
) -> Unwarped:
    """The field and corrected image of two volumes ``(X, Y, Z)`` acquired with opposite
    phase-encode directions along voxel ``axis``, on one grid and already free of head motion.

    ``field`` is the shift of ``up`` in voxels: a point that belongs at ``y`` appears at ``y + h(y)``
    in ``up`` and at ``y - h(y)`` in ``down``. It equals the off-resonance in Hz times the total
    readout time in seconds, with the sign of ``up``'s phase-encode direction. ``levels`` holds
    ``(blur, knot spacing, steps)`` in voxels, coarsest first, and ``smooth`` weighs the bending
    penalty. Where neither image has signal the field is extrapolation.
    """
    _check_axis(axis)
    for name, x in (("up", up), ("down", down)):
        if not x.is_floating_point() or x.ndim != 3:
            raise ValueError(f"{name} must be a real floating-point volume (X, Y, Z)")
    if up.shape != down.shape or up.shape[axis] < 4:
        raise ValueError("up and down must have one shape, at least 4 voxels along axis")
    if not levels or any(b < 0 or s < 1 or n < 0 for b, s, n in levels) or not smooth >= 0:
        raise ValueError("levels holds (blur >= 0, spacing >= 1, steps >= 0); smooth must be >= 0")
    return dispatch.op(
        SUSCEPTIBILITY, up, down, axis=int(axis), levels=tuple(tuple(v) for v in levels),
        smooth=float(smooth),
    )  # fmt: skip


def unwarp(image: Any, field: Any, *, axis: int, polarity: int = 1) -> Any:
    """``image`` ``(..., X, Y, Z)`` corrected by a ``field`` of :func:`estimate_susceptibility`:
    ``image(y + p h) (1 + p h')``, with ``polarity`` ``p`` 1 for images phase-encoded as ``up`` and
    -1 as ``down``. Every volume of a series with that encoding takes the same field."""
    _check_axis(axis)
    if polarity not in (1, -1):
        raise ValueError(f"polarity must be 1 or -1, got {polarity!r}")
    if not image.is_floating_point() or image.ndim < 3 or field.ndim != 3:
        raise ValueError("image must be real (..., X, Y, Z) and field (X, Y, Z)")
    if image.shape[-3:] != field.shape or image.device != field.device:
        raise ValueError(f"field {tuple(field.shape)} does not match image {tuple(image.shape)}")
    return dispatch.op(UNWARP, image, field, axis=int(axis), polarity=int(polarity))
