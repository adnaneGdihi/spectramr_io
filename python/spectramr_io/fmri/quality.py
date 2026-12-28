"""Quality measures of a series: temporal SNR, head displacement, DVARS, signal change and seed
correlation."""

from __future__ import annotations

import math
from typing import Any

__all__ = ["dvars", "framewise_displacement", "percent_signal_change", "seed_correlation", "tsnr"]


def _series(series: Any) -> Any:
    if not series.is_floating_point() or series.ndim < 2 or series.shape[-1] < 2:
        raise ValueError("series must be a real floating-point tensor (..., T) with T of 2 or more")
    return series


def _voxels(series: Any, mask: Any, what: str = "mask") -> Any:
    """``(voxel, T)`` of the voxels in ``mask``."""
    import torch

    if mask is None:
        return series.reshape(-1, series.shape[-1])
    if mask.dtype != torch.bool or mask.shape != series.shape[:-1] or not bool(mask.any()):
        raise ValueError(f"{what} must be a non-empty boolean {tuple(series.shape[:-1])} tensor")
    return series[mask]


def tsnr(series: Any) -> Any:
    """Mean over time divided by the standard deviation (``T - 1``); 0 where a voxel is constant.
    Drift counts as noise: remove it first to measure the noise alone."""
    import torch

    std, mean = torch.std_mean(_series(series), -1)
    return torch.where(std > 0, mean / std, 0.0)


def percent_signal_change(series: Any, baseline: Any = None) -> Any:
    """``100 (x - b) / b`` with ``b`` the temporal mean, or ``baseline (...)``; 0 where ``b`` is 0."""
    import torch

    x = _series(series)
    b = x.mean(-1) if baseline is None else baseline
    if b.shape != x.shape[:-1]:
        raise ValueError(f"baseline must have shape {tuple(x.shape[:-1])}")
    b = b[..., None]
    return torch.where(b != 0, 100 * (x - b) / b, 0.0)


def dvars(series: Any, mask: Any = None) -> Any:
    """``(T,)``: the root mean square over voxels of the change from the volume before, 0 for the
    first (Power et al., NeuroImage 59, 2012). In the units of the series."""
    import torch

    step = _voxels(_series(series), mask).diff(dim=-1)
    out = step.square().mean(0).sqrt()
    return torch.cat([out.new_zeros(1), out])


def framewise_displacement(motion: Any, *, angles: str, radius_mm: float = 50.0) -> Any:
    """``(T,)``: the sum of the absolute changes of the three translations (mm) and of the arcs that
    the three rotations draw on a sphere of ``radius_mm`` (Power et al. 2012), 0 for the first
    volume. ``motion (T, 6)`` is ``tx ty tz rx ry rz``; ``angles`` is ``"rad"`` or ``"deg"``."""
    import torch

    if angles not in ("rad", "deg"):
        raise ValueError(f"angles must be 'rad' or 'deg', got {angles!r}")
    if motion.ndim != 2 or motion.shape[1] != 6 or not motion.is_floating_point():
        raise ValueError("motion must be a floating-point (T, 6) tensor: tx ty tz rx ry rz")
    if not radius_mm > 0:
        raise ValueError(f"radius_mm must be positive, got {radius_mm}")
    arc = radius_mm * (math.pi / 180 if angles == "deg" else 1.0)
    weight = motion.new_tensor([1.0] * 3 + [arc] * 3)
    out = (motion.diff(dim=0).abs() * weight).sum(-1)
    return torch.cat([out.new_zeros(1), out])


def seed_correlation(series: Any, seed: Any, *, confounds: Any = None) -> Any:
    """The Pearson correlation of every voxel with the mean course of the ``seed`` voxels, after
    ``confounds (T, K)`` and the mean are regressed out of both. 0 where nothing is left."""
    import torch

    x = _series(series).to(torch.float64)
    n = x.shape[-1]
    base = x.new_ones((n, 1))
    if confounds is not None:
        extra = torch.as_tensor(confounds, dtype=torch.float64, device=x.device)
        base = torch.cat([base, extra[:, None] if extra.ndim == 1 else extra], 1)
    basis = torch.linalg.qr(base).Q
    flat = x.reshape(-1, n)
    left = flat - (flat @ basis) @ basis.T
    mean = _voxels(left.reshape(x.shape), seed, "seed").mean(0)
    norms = left.norm(dim=-1) * mean.norm()
    out = torch.where(norms > 1e-12 * flat.norm(dim=-1) * mean.norm(), left @ mean / norms, 0.0)
    return out.reshape(x.shape[:-1]).to(series.dtype)
