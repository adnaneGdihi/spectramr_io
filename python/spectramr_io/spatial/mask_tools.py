"""Binary mask operations in millimetres: grow, shrink, open, close, fill holes, keep the largest
piece. Integer or exact comparisons only, so CPU and CUDA give the same mask."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

__all__ = [
    "MASK", "MASK_OPS", "close_mask", "components", "fill_holes", "grow", "largest_component", "mask_run",
    "open_mask", "shrink",
]  # fmt: skip


#: The op's row in ``coverage.TENSOR_OPS``.
MASK = "spatial:mask"


def _shifted(x: Any, axis: int, by: int, fill: Any) -> Any:
    """``x`` moved by ``by`` voxels along ``axis``; the voxels that enter hold ``fill``."""
    import torch

    n = x.shape[axis]
    if abs(by) >= n:
        return torch.full_like(x, fill)
    edge = torch.full_like(x.narrow(axis, 0, abs(by)), fill)
    if by >= 0:
        return torch.cat((edge, x.narrow(axis, 0, n - by)), axis)
    return torch.cat((x.narrow(axis, -by, n + by), edge), axis)


def _within(mask: Any, spacing: Sequence[float], radius: float) -> Any:
    """Voxels whose centre is at most ``radius`` mm from a voxel of ``mask``: the squared distance,
    one axis at a time."""
    import torch

    limit = radius * radius * (1 + 1e-9)
    d = torch.where(mask, 0.0, torch.inf).double()
    for axis, s in enumerate(spacing):
        near = d
        for k in range(1, int(radius / s + 1e-9) + 1):
            for by in (k, -k):
                near = torch.minimum(near, _shifted(d, axis, by, torch.inf) + (k * s) ** 2)
        d = near
    return d <= limit


def components(mask: Any) -> Any:
    """A label per voxel of ``mask``: the smallest flat index of its face-connected piece, and
    ``mask.numel()`` outside."""
    import torch

    n = mask.numel()
    voxel = mask.flatten().nonzero()[:, 0]  # rising, so the lowest place is the lowest index
    place = torch.empty(n, dtype=torch.long, device=mask.device)
    place[voxel] = torch.arange(len(voxel), device=mask.device)
    place = place.view(mask.shape)
    pairs = []
    for axis, size in enumerate(mask.shape):
        low, high = mask.narrow(axis, 0, size - 1), mask.narrow(axis, 1, size - 1)
        both = low & high
        ends = (place.narrow(axis, at, size - 1)[both] for at in (0, 1))
        pairs.append(torch.stack(tuple(ends)))
    a, b = torch.cat(pairs, 1)
    root = torch.arange(len(voxel), device=mask.device)
    while len(a):
        # Hook the higher root of each pair to the lower, then follow the links down.
        root.scatter_reduce_(0, torch.maximum(a, b), torch.minimum(a, b), "amin")
        while True:
            down = root[root]
            if torch.equal(down, root):
                break
            root = down
        a, b = root[a], root[b]
        apart = a != b
        a, b = a[apart], b[apart]
    out = torch.full((n,), n, device=mask.device)
    out[voxel] = voxel[root]
    return out.view(mask.shape)


def _largest(mask: Any) -> Any:
    import torch

    label = components(mask).flatten()
    count = torch.bincount(label, minlength=mask.numel() + 1)[:-1]
    return (label == count.argmax()).view(mask.shape) & mask


def _filled(mask: Any) -> Any:
    import torch

    label = components(~mask)
    edge = torch.zeros(mask.numel() + 1, dtype=torch.bool, device=mask.device)
    for axis, n in enumerate(mask.shape):
        for at in (0, n - 1):
            edge[label.select(axis, at).flatten()] = True
    return mask | ~edge[label]


def _shrunk(mask: Any, spacing: Sequence[float], mm: float) -> Any:
    return ~_within(~mask, spacing, mm)


MASK_OPS = {
    "grow": _within,
    "shrink": _shrunk,
    "open": lambda x, s, mm: _within(_shrunk(x, s, mm), s, mm),
    "close": lambda x, s, mm: _closed(x, s, mm),
    "fill_holes": lambda x, s, mm: _filled(x),
    "largest": lambda x, s, mm: _largest(x),
}


def _closed(mask: Any, spacing: Sequence[float], mm: float) -> Any:
    """Grown past the border of the volume first, so the border does not shrink the result."""
    import torch.nn.functional as F

    pad = [int(mm / s + 1e-9) + 1 for s in spacing]
    wide = F.pad(mask, [p for a in reversed(pad) for p in (a, a)])
    out = _shrunk(_within(wide, spacing, mm), spacing, mm)
    return out[tuple(slice(p, p + n) for p, n in zip(pad, mask.shape, strict=True))]


def mask_run(mask: Any, *, what: str, spacing: Sequence[float], mm: float,
             frame: tuple[int, int] | None = None) -> Any:  # fmt: skip
    """The entry of the ``spatial:mask`` on both backends."""
    return MASK_OPS[what](mask, spacing, mm)


def _run(mask: Any, what: str, spacing: Sequence[float] = (1.0, 1.0, 1.0), mm: float = 0.0) -> Any:
    import torch

    from spectramr_io import dispatch

    if mask.dtype != torch.bool or mask.ndim != 3:
        raise ValueError(f"a mask is a boolean (X, Y, Z) tensor, got {mask.dtype} {mask.ndim}-D")
    steps = tuple(float(s) for s in spacing)
    if len(steps) != 3 or not min(steps) > 0 or not mm >= 0:
        raise ValueError(
            f"spacing must be three positive mm and the radius >= 0, got {steps}, {mm}"
        )
    return dispatch.op(MASK, mask, what=what, spacing=steps, mm=float(mm))


def grow(mask: Any, spacing: Sequence[float], mm: float) -> Any:
    """Adds every voxel within ``mm`` of ``mask``."""
    return _run(mask, "grow", spacing, mm)


def shrink(mask: Any, spacing: Sequence[float], mm: float) -> Any:
    """Removes every voxel within ``mm`` of a voxel outside; the volume's border is not outside."""
    return _run(mask, "shrink", spacing, mm)


def open_mask(mask: Any, spacing: Sequence[float], mm: float) -> Any:
    """Removes parts thinner than about ``2 mm``."""
    return _run(mask, "open", spacing, mm)


def close_mask(mask: Any, spacing: Sequence[float], mm: float) -> Any:
    """Fills gaps narrower than about ``2 mm``."""
    return _run(mask, "close", spacing, mm)


def fill_holes(mask: Any) -> Any:
    """Fills every hole that does not reach the volume's border (face-connected background)."""
    return _run(mask, "fill_holes")


def largest_component(mask: Any) -> Any:
    """The largest face-connected piece; the one with the lowest index if two are equal."""
    return _run(mask, "largest")
