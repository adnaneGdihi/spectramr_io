"""Directions on the sphere and the real, even spherical harmonics on them."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def hemisphere(n: int) -> np.ndarray:
    """``n`` nearly even unit vectors with ``z >= 0`` (a Fibonacci lattice), ``(n, 3)``."""
    k = np.arange(n) + 0.5
    z = k / n
    phi = k * math.pi * (3 - math.sqrt(5))
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


def degrees_orders(lmax: int) -> list[tuple[int, int]]:
    """``(l, m)`` of the even basis up to ``lmax``, ``(lmax + 1)(lmax + 2) / 2`` of them."""
    if lmax < 0 or lmax % 2:
        raise ValueError(f"lmax must be even and >= 0, got {lmax}")
    return [(deg, m) for deg in range(0, lmax + 1, 2) for m in range(-deg, deg + 1)]


def degree_of(n: int) -> int | None:
    """The even ``lmax`` whose basis has ``n`` functions, ``None`` where there is none."""
    lmax = round((math.sqrt(8 * n + 1) - 3) / 2)
    if lmax < 0 or lmax % 2 or (lmax + 1) * (lmax + 2) // 2 != n:
        return None
    return lmax


def harmonics(directions: Any, lmax: int) -> Any:
    """The orthonormal real harmonics of even degree at unit vectors ``(..., 3)``:
    ``(..., (lmax+1)(lmax+2)/2)``, ordered as :func:`degrees_orders`."""
    import torch

    d = directions.double()
    x = d[..., 2].clamp(-1, 1)
    phi = torch.atan2(d[..., 1], d[..., 0])
    sin = torch.sqrt((1 - x * x).clamp(min=0))
    # Associated Legendre functions normalised for the sphere, by the stable recurrence in l.
    legendre = {}
    diagonal = torch.full_like(x, math.sqrt(1 / (4 * math.pi)))
    for m in range(lmax + 1):
        if m:
            diagonal = math.sqrt((2 * m + 1) / (2 * m)) * sin * diagonal
        legendre[m, m] = diagonal
        if m < lmax:
            legendre[m + 1, m] = math.sqrt(2 * m + 3) * x * diagonal
        for deg in range(m + 2, lmax + 1):
            a = math.sqrt((4 * deg * deg - 1) / (deg * deg - m * m))
            b = math.sqrt(((deg - 1) ** 2 - m * m) / (4 * (deg - 1) ** 2 - 1))
            legendre[deg, m] = a * (x * legendre[deg - 1, m] - b * legendre[deg - 2, m])
    columns = []
    for deg, m in degrees_orders(lmax):
        p = legendre[deg, abs(m)]
        if m < 0:
            columns.append(math.sqrt(2) * p * torch.sin(-m * phi))
        elif m > 0:
            columns.append(math.sqrt(2) * p * torch.cos(m * phi))
        else:
            columns.append(p)
    return torch.stack(columns, -1)
