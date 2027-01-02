"""Coloured, signal-dependent complex noise as a vendor's reconstruction leaves it in the image."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch

from spectramr_io.filter_entries import _freqs
from spectramr_io.low_field.fourier import centred_ft

__all__ = [
    "VARIANCE_LAWS", "add_noise", "coloured_noise", "gaussian_inplane", "head_level", "line_power",
    "white_noise",
]  # fmt: skip

#: Local brightness (over the brain mean) below which the vendor's image has no noise left.
_DARK = 0.3
#: Half the side of the square ``head_level`` averages over.
_BOX_MM = 30.0
#: Variance over its reference as a function of local brightness.
VARIANCE_LAWS = {
    "constant": lambda b: (b / _DARK).clamp(0.0, 1.0),
    "brightness": lambda b: b.clamp_min(0.0),
    # A linear reconstruction of raw data: the same noise in air as in the head.
    "uniform": torch.ones_like,
}


def line_power(correlation: Sequence[float], n: int, device: torch.device) -> torch.Tensor:
    """Power on the centred ``n``-sample axis from the correlation at lags 0, 1, 2, ... (zero after)."""
    lags = torch.arange(len(correlation), device=device, dtype=torch.float32)
    r = torch.tensor(correlation, device=device, dtype=torch.float32)
    waves = torch.cos(2.0 * math.pi * lags[:, None] * _freqs(n, torch.float32, device)[None])
    power = r[0] + 2.0 * (r[1:, None] * waves[1:]).sum(0)
    return power.clamp_min(0.0)


def white_noise(shape: Sequence[int], seed: int, device: torch.device) -> torch.Tensor:
    """Complex ``shape`` white noise, variance 1 per component, from ``seed`` on ``device``."""
    g = torch.Generator(device=device).manual_seed(int(seed))
    real, imag = (
        torch.empty(tuple(shape), device=device).normal_(0.0, 1.0, generator=g) for _ in range(2)
    )
    return torch.complex(real, imag)


def coloured_noise(
    white: torch.Tensor,
    correlation: tuple[Sequence[float], Sequence[float], Sequence[float]],
) -> torch.Tensor:
    """``white`` ``[..., S, H, W]`` correlated along slice, row, column; its variance is kept."""
    axes = zip(correlation, white.shape[-3:], strict=True)
    s, r, c = (line_power(q, n, white.device) for q, n in axes)
    power = s[:, None, None] * r[:, None] * c
    batch = white.reshape(-1, *white.shape[-3:])
    k = centred_ft(batch, 3) * (power / power.mean()).sqrt()
    return centred_ft(k, 3, inverse=True).reshape(white.shape)


def head_level(image: torch.Tensor, spacing_mm: Sequence[float]) -> torch.Tensor:
    """Mean of each magnitude volume ``[..., S, H, W]`` in a 60 mm square around the head's centre,
    over the middle half of its slices, as ``[..., 1, 1, 1]``.

    It stands for the brain mean where there is no brain mask. The centre is that of the pixels above
    half of the 99th percentile; ``spacing_mm`` is ``(row, column)``. An empty volume gives 0.
    """
    slices, rows, cols = image.shape[-3:]
    x = image.narrow(-3, slices // 4, max(1, slices - 2 * (slices // 4)))
    top = torch.quantile(x.flatten(-3)[..., ::7], 0.99, dim=-1)[..., None, None, None]
    head = (x > 0.5 * top).float()
    count = head.sum((-3, -2, -1), keepdim=True).clamp_min(1.0)
    at = [torch.arange(n, device=x.device, dtype=x.dtype) for n in (rows, cols)]
    inside = torch.ones_like(head)
    for axis, mm in zip((at[0][:, None], at[1]), spacing_mm, strict=True):
        centre = (head * axis).sum((-3, -2, -1), keepdim=True) / count
        inside = inside * ((axis - centre).abs() <= _BOX_MM / mm)
    return (x * inside).sum((-3, -2, -1), keepdim=True) / inside.sum(
        (-3, -2, -1), keepdim=True
    ).clamp_min(1.0)


def gaussian_inplane(x: torch.Tensor, fwhm_px: float) -> torch.Tensor:
    """Gaussian blur of the last two axes, as a window on their k-space."""
    if fwhm_px <= 0:
        return x
    fy, fx = (_freqs(n, torch.float32, x.device) for n in x.shape[-2:])
    window = torch.exp(
        -2.0 * (math.pi**2) * ((fwhm_px / 2.35482) ** 2) * (fy[:, None] ** 2 + fx**2)
    )
    return centred_ft(centred_ft(x.to(torch.complex64), 2) * window, 2, inverse=True).real


def add_noise(
    volume: torch.Tensor,
    level: torch.Tensor,
    *,
    variance: float,
    law: str,
    correlation: tuple[Sequence[float], Sequence[float], Sequence[float]],
    scale: float,
    white: Callable[[], torch.Tensor],
) -> torch.Tensor:
    """Magnitude of ``volume`` ``[..., S, H, W]`` plus complex noise of SD
    ``scale * level * sqrt(variance * law(b))``, coloured from what ``white()`` draws.

    ``b`` is the local brightness of the noise-free image over ``level``, its mean in the brain.
    """
    if law not in VARIANCE_LAWS:
        raise ValueError(f"unknown variance law {law!r}; known: {sorted(VARIANCE_LAWS)}")
    if scale == 0.0:
        return volume
    # The laws that read the brightness were fitted on one smoothed by a Gaussian of 1.5 voxels SD.
    b = volume if law == "uniform" else gaussian_inplane(volume, 1.5 * 2.35482) / level
    sd = scale * level * (variance * VARIANCE_LAWS[law](b)).sqrt()
    return (volume + sd * coloured_noise(white(), correlation)).abs()
