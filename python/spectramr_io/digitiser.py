"""The receiver's analogue-to-digital converter, applied to the samples of a simulated scan.

This is a converter with a fixed full scale, so it can clip and its step does not follow each
image. The degradation ``adc_quantization`` is another model: its step follows the k-space peak.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from typing import Any

from spectramr_io.reception import white

__all__ = ["GAINS", "Digitised", "Digitiser", "digitise"]

#: How the receiver sets its gain.
GAINS = ("common", "per_coil")


@dataclass(frozen=True)
class Digitiser:
    """``bits`` per component. The receiver gain puts the largest component of the scan at ``fill``
    of the full scale, one gain for all coils; above 1 it clips. The converter runs
    ``oversampling`` times faster than the samples it delivers.

    ``gain="per_coil"`` gives each coil its own gain, from its own largest component; it is undone in
    the samples. ``coil_gain`` ``(coil,)`` is what stays: a factor on each channel, real or complex, that
    the reconstruction does not know. ``cubic`` is a nonlinearity of the converter, which delivers
    ``v + cubic v^3 / full_scale^2`` of an input ``v`` that saturates at the full scale. ``clock_jitter_ps`` is the rms error of the instants of a converter that
    samples the carrier of ``carrier_mhz`` itself: a phase per sample, drawn from ``jitter_seed`` and
    common to all coils."""

    bits: int = 16
    fill: float = 0.8
    oversampling: int = 1
    gain: str = "common"
    coil_gain: tuple[complex, ...] | None = None
    cubic: float = 0.0
    clock_jitter_ps: float = 0.0
    carrier_mhz: float | None = None
    jitter_seed: int | None = None

    def __post_init__(self) -> None:
        for name, low, high in (("bits", 2, 24), ("oversampling", 1, 2**20)):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or not low <= v <= high:
                raise ValueError(f"Digitiser.{name} must be an int in [{low}, {high}], got {v!r}")
        if not 0 < self.fill < float("inf"):
            raise ValueError(f"Digitiser.fill must be positive and finite, got {self.fill!r}")
        if self.gain not in GAINS:
            raise ValueError(f"Digitiser.gain must be one of {GAINS}, got {self.gain!r}")
        if not abs(self.cubic) <= 1 / 3:
            raise ValueError(f"Digitiser.cubic must be in [-1/3, 1/3], got {self.cubic!r}")
        if self.coil_gain is not None:
            gains = tuple(complex(g) for g in self.coil_gain)
            if not gains or not all(cmath.isfinite(g) and g != 0 for g in gains):
                raise ValueError(f"Digitiser.coil_gain needs finite factors, not 0, got {gains}")
            object.__setattr__(self, "coil_gain", gains)
        if not 0 <= self.clock_jitter_ps < float("inf"):
            raise ValueError(f"Digitiser.clock_jitter_ps must be >= 0, got {self.clock_jitter_ps!r}")
        if self.clock_jitter_ps and (self.jitter_seed is None or not self.carrier_mhz):
            raise ValueError("Digitiser.clock_jitter_ps needs carrier_mhz and jitter_seed")

    @property
    def jitter_rad(self) -> float:
        """The rms phase that the clock leaves on a sample, averaged over the conversions in it."""
        if not self.clock_jitter_ps:
            return 0.0
        turns = float(self.carrier_mhz or 0.0) * 1e6 * self.clock_jitter_ps * 1e-12
        return 2.0 * math.pi * turns / self.oversampling**0.5


@dataclass(frozen=True)
class Digitised:
    """0-d tensors on the scan's device, ``full_scale`` and ``lsb`` ``(coil,)`` with a gain per coil. ``lsb`` is the converter's step in signal units,
    ``noise_lsb`` the noise ahead of decimation in steps (below about 0.5 it does not dither) and
    ``clipped`` the share of components at the limit."""

    full_scale: Any
    lsb: Any
    noise_lsb: Any
    clipped: Any


def digitise(signal: Any, digitiser: Digitiser, noise_std: Any) -> tuple[Any, Digitised]:
    """``signal`` (complex64) as the converter delivers it. ``noise_std`` per component is the
    noise ``signal`` already carries, a number or a tensor that broadcasts to it.

    Averaging ``M`` conversions divides the step by ``sqrt(M)`` where the noise ahead of the
    average spans half a step or more, and leaves it as it is elsewhere.
    """
    import torch

    if digitiser.jitter_rad:
        signal = signal * _jitter(signal, digitiser)
    parts = torch.view_as_real(signal).double()
    noise = torch.as_tensor(noise_std, dtype=torch.float64, device=parts.device)
    root = digitiser.oversampling**0.5
    levels = 2.0 ** (digitiser.bits - 1)
    each = digitiser.gain == "per_coil"
    peak = parts.abs().flatten(1).amax(1) if each else parts.abs().amax()
    full = peak.clamp_min(torch.finfo(torch.float32).tiny) / digitiser.fill
    if each:
        full = full.view(-1, *(1,) * (signal.ndim - 1))
    lsb = full / levels
    noise_lsb = noise * root / lsb
    step = torch.where(noise_lsb >= 0.5, lsb / root, lsb)
    if step.ndim:
        step = step[..., None]
    if each:
        full, lsb = full[..., None], lsb[..., None]
    low, high = -full, full - lsb
    beyond = (parts < low) | (parts > high)
    if digitiser.cubic:
        # The input saturates first: beyond the full scale a negative cubic term would fold it back.
        held = parts.clamp(-full, full)
        parts = held + digitiser.cubic * held**3 / full**2
        beyond = beyond | (parts < low) | (parts > high)
    clipped = beyond.double().mean()
    out = (torch.round(parts.clamp(low, high) / step) * step).float()
    if each:
        full, lsb = full.flatten(), lsb.flatten()
    info = Digitised(full.float(), lsb.float(), noise_lsb.min().float(), clipped.float())
    out = torch.view_as_complex(out.contiguous())
    if digitiser.coil_gain is not None:
        if len(digitiser.coil_gain) != len(out):
            raise ValueError(f"Digitiser.coil_gain needs {len(out)} factors, one a coil")
        gains = torch.tensor(digitiser.coil_gain, dtype=torch.complex64, device=out.device)
        out = out * gains.view(-1, *(1,) * (out.ndim - 1))
    return out, info


def _jitter(signal: Any, digitiser: Digitiser) -> Any:
    """``(1, ...)`` phase factors of the clock, one per sample for all coils."""
    import torch

    size = (1, signal[0].numel())
    drawn = white(size, digitiser.jitter_rad, digitiser.jitter_seed, signal.device)
    return torch.polar(torch.ones_like(drawn.real), drawn.real).view(1, *signal.shape[1:])
