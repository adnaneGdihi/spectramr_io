"""The noise and the SNR of a scan, measured alike in real and in simulated data.

:func:`noise_figures` describes signal-free samples of the receiver: level, balance, colour, tails and
correlation between the coils. :func:`repeat_snr` takes the SNR from two repeats of one scan and
:func:`received_snr0` turns it into the ``snr0`` of ``ScannerCondition``. For the covariance of a scan
without a noise reading there is ``noise_fit``. All run on the device of their tensors and return host numbers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io.dispatch import exact_products

__all__ = ["NoiseFigures", "RepeatSnr", "noise_figures", "received_snr0", "repeat_snr"]


@dataclass(frozen=True)
class NoiseFigures:
    """Of white, circular, Gaussian noise ``imbalance`` is 1 and the others from ``mean`` to ``excess_kurtosis`` are 0,
    each within about ``1 / sqrt(count)`` (``sqrt(6 / count)`` for the kurtosis, over the 2 ``count`` components).

    ``std`` is per component and coil. ``mean`` is the size of the mean over ``std``, ``imbalance`` the std of
    the real over that of the imaginary part and ``cross`` their correlation, the worst coil each.
    ``lag`` is the size of the correlation of neighbouring samples of a reading, by lag 1, 2, ...;
    ``excess_kurtosis`` is above 0 for spikes and interference. ``correlation`` is the coils' matrix and
    ``coupling`` the root mean square of its off-diagonal sizes (0 for one coil)."""

    count: int
    std: tuple[float, ...]
    mean: float
    imbalance: float
    cross: float
    lag: tuple[float, ...]
    excess_kurtosis: float
    covariance: np.ndarray
    correlation: np.ndarray

    @property
    def coupling(self) -> float:
        n = len(self.std)
        if n < 2:
            return 0.0
        off = np.abs(self.correlation[~np.eye(n, dtype=bool)])
        return float(np.sqrt((off**2).mean()))


def noise_figures(samples: Any, *, lags: int = 3) -> NoiseFigures:
    """The figures of ``samples``, complex ``(coil, reading, sample)`` or ``(coil, sample)`` without
    signal: a noise reading, or the outer k-space of a scan, which still holds some signal."""
    import torch

    if not samples.is_complex() or samples.ndim not in (2, 3):
        raise ValueError("noise_figures takes complex (coil, reading, sample) or (coil, sample)")
    x = samples.to(torch.complex128)
    x = x[:, None] if x.ndim == 2 else x
    coils, readings, length = x.shape
    if length <= lags or readings * length < 16:
        raise ValueError(f"noise_figures: {tuple(samples.shape)} is too short for {lags} lags")
    count = readings * length
    mean = x.mean((1, 2), keepdim=True)
    x = x - mean
    flat = x.reshape(coils, -1)
    parts = torch.view_as_real(flat)  # (coil, sample, 2)
    power = parts.square().mean(1)  # (coil, 2)
    if not bool((power > 0).all() & torch.isfinite(power).all()):
        raise ValueError("noise_figures: a coil has no noise or a value that is not finite")
    std = power.mean(1).sqrt()
    balance = (power[:, 0] / power[:, 1]).sqrt()
    cross = (parts[..., 0] * parts[..., 1]).mean(1) / power.prod(1).sqrt()
    fourth = parts.square().square().mean(1) / power.square() - 3.0
    total = 2.0 * std.square()
    lag = [
        ((x[..., k:] * x[..., :-k].conj()).mean((1, 2)).abs() / total).mean()
        for k in range(1, lags + 1)
    ]
    with exact_products(flat):
        covariance = flat @ flat.mH / count / 2.0  # per component, as noise_std is
    correlation = covariance / (std[:, None] * std[None])
    worst = balance[(balance.log()).abs().argmax()]
    scalars = torch.stack(
        [(mean.abs().flatten() / std).amax(), worst, cross.abs().amax(), fourth.mean(), *lag]
    ).tolist()
    return NoiseFigures(
        count=count,
        std=tuple(std.tolist()),
        mean=scalars[0],
        imbalance=scalars[1],
        cross=scalars[2],
        excess_kurtosis=scalars[3],
        lag=tuple(scalars[4:]),
        covariance=covariance.cpu().numpy(),
        correlation=correlation.cpu().numpy(),
    )


@dataclass(frozen=True)
class RepeatSnr:
    """Per region ``signal`` and ``noise_std`` (per component, in the units of the first image) and their
    ratio ``snr``. ``gain`` is what the second image was multiplied by, and ``drift_rad`` turned."""

    snr: dict[int, float]
    signal: dict[int, float]
    noise_std: float
    gain: float
    drift_rad: float


def repeat_snr(first: Any, second: Any, labels: Any) -> RepeatSnr:
    """The SNR of each label (but 0) of ``labels`` from two repeats of one image, complex or magnitude.

    One gain, and for complex images one phase, is fitted over the regions; what is left of the
    difference is noise, and motion, drift and unstable artefacts with it: the SNR is a lower bound. The magnitude
    of a region should lie above three times the noise, or its difference is that of the noise floor."""
    import torch

    if first.shape != second.shape or labels.shape != first.shape:
        raise ValueError("repeat_snr: the two images and the labels must have one shape")
    if first.is_complex() != second.is_complex():
        raise ValueError("repeat_snr: give two complex or two magnitude images")
    where = labels > 0
    if int(where.sum()) < 16:
        raise ValueError("repeat_snr: the labels hold fewer than 16 pixels")
    kind = torch.complex128 if first.is_complex() else torch.float64
    a, b = first.to(kind)[where], second.to(kind)[where]
    # Symmetric in the two images: least squares of a on b would shrink the gain by the noise. The
    # gain is the receiver's, so it scales the noise of b as well: a and size b are equally noisy.
    size = (a.abs().square().sum() / b.abs().square().sum()).sqrt()
    turn = torch.vdot(b, a)
    if not bool(turn.abs() > 0):
        raise ValueError("repeat_snr: the two images have nothing in common")
    turn = turn / turn.abs()
    left = a - size * turn * b
    degrees = 2 if first.is_complex() else 1
    noise = (left.abs().square().mean() / degrees / 2.0).sqrt()
    region = labels[where].long()
    ids = torch.unique(region)
    mean = (a.abs() + size * b.abs()) / 2.0
    count = torch.bincount(region)[ids]
    signal = (torch.bincount(region, weights=mean)[ids] / count).tolist()
    level = float(noise)
    if not level > 0:
        raise ValueError("repeat_snr: the two images are the same up to a gain")
    names = [int(v) for v in ids.tolist()]
    return RepeatSnr(
        snr={n: s / level for n, s in zip(names, signal, strict=True)},
        signal=dict(zip(names, signal, strict=True)),
        noise_std=level,
        gain=float(size),
        drift_rad=float(torch.angle(turn)) if first.is_complex() else 0.0,
    )


def received_snr0(snr: float, unit_signal: float, *, voxel_mm3: float, sampled_s: float) -> float:
    """The ``snr0`` that gives an image SNR (over the noise per component) where the noise-free signal is
    ``unit_signal`` of a density of 1. ``sampled_s`` is the time in which all samples of the image
    were taken. It holds at the field of the scan: give that as ``snr0_field_t`` too. Where only a share
    of k-space was sampled and the rest filled with zeros, give the voxel over that share."""
    values = (snr, unit_signal, voxel_mm3, sampled_s)
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError(f"received_snr0: all values must be positive, got {values}")
    return snr / (unit_signal * voxel_mm3 * math.sqrt(sampled_s))
