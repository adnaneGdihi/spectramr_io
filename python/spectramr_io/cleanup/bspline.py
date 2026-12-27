"""Uniform cubic B-splines on a regular grid: one basis matrix per axis, applied as matrix products,
so sums have one order on CUDA too."""

from __future__ import annotations

from typing import Any

from spectramr_io.dispatch import exact_products
from spectramr_io.spatial.similarity import cubic_weights

__all__ = ["basis", "separable"]


def basis(positions: Any, mesh: int) -> Any:
    """The weights ``(len(positions), mesh + 3)`` of the control points of a spline with ``mesh``
    intervals over [0, 1], at ``positions`` in [0, 1]."""
    import torch

    at = positions.double() * mesh
    low = at.floor().clamp(0, mesh - 1)
    weights = cubic_weights((at - low)[:, None])
    out = weights.new_zeros((len(at), mesh + 3))
    return out.scatter_(1, low.long()[:, None] + torch.arange(4, device=at.device), weights).float()


def separable(x: Any, a: Any, b: Any, c: Any) -> Any:
    """``x`` ``(I, J, K)`` multiplied by one matrix along each axis: ``a`` is ``(X, I)``, and so on."""
    import torch

    with exact_products(x):
        x = torch.einsum("xi,ijk->xjk", a, x)
        x = torch.einsum("yj,xjk->xyk", b, x)
        return torch.einsum("zk,xyk->xyz", c, x)
