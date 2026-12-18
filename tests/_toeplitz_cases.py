"""Inputs and the error measure shared by the host and CUDA Toeplitz tests."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch


def radial(spokes: int, n: int, m: int) -> np.ndarray:
    """`(2, m)` float32 golden-angle radial samples, radians per voxel."""
    ang = np.arange(spokes) * math.pi * (3 - math.sqrt(5))
    r = (np.arange(n) - n / 2) / (n / 2) * math.pi
    k = np.stack([np.outer(np.cos(ang), r).ravel(), np.outer(np.sin(ang), r).ravel()])
    return np.ascontiguousarray(k[:, :m].astype(np.float32))


def images(shape: tuple[int, ...], seed: int) -> np.ndarray:
    """Complex64 standard-normal images."""
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)


def radial_t(spokes: int, n: int, m: int) -> torch.Tensor:
    return torch.from_numpy(radial(spokes, n, m))


def images_t(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    return torch.from_numpy(images(shape, seed))


def rel(got: Any, want: Any) -> float:
    """Max error of `got` against `want`, as a fraction of `want`'s peak, in float64."""

    def c128(v: Any) -> np.ndarray:
        v = v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v
        return np.asarray(v, dtype=np.complex128)

    a, b = c128(got), c128(want)
    return float(np.abs(a - b).max() / np.abs(b).max())
