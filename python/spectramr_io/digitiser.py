"""The receiver's analogue-to-digital converter, applied to the samples of a simulated scan.

This is a converter with a fixed full scale, so it can clip and its step does not follow each
image. The degradation ``adc_quantization`` is another model: its step follows the k-space peak.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["Digitised", "Digitiser", "digitise"]


@dataclass(frozen=True)
class Digitiser:
    """``bits`` per component. The receiver gain puts the largest component of the scan at ``fill``
    of the full scale, one gain for all coils; above 1 it clips. The converter runs
    ``oversampling`` times faster than the samples it delivers."""

    bits: int = 16
    fill: float = 0.8
    oversampling: int = 1

    def __post_init__(self) -> None:
        for name, low, high in (("bits", 2, 24), ("oversampling", 1, 2**20)):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or not low <= v <= high:
                raise ValueError(f"Digitiser.{name} must be an int in [{low}, {high}], got {v!r}")
        if not 0 < self.fill < float("inf"):
            raise ValueError(f"Digitiser.fill must be positive and finite, got {self.fill!r}")


@dataclass(frozen=True)
class Digitised:
    """0-d tensors on the scan's device. ``lsb`` is the converter's step in signal units,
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

    parts = torch.view_as_real(signal).double()
    noise = torch.as_tensor(noise_std, dtype=torch.float64, device=parts.device)
    root = digitiser.oversampling**0.5
    levels = 2.0 ** (digitiser.bits - 1)
    full = parts.abs().amax().clamp_min(torch.finfo(torch.float32).tiny) / digitiser.fill
    lsb = full / levels
    noise_lsb = noise * root / lsb
    step = torch.where(noise_lsb >= 0.5, lsb / root, lsb)
    if step.ndim:
        step = step[..., None]
    low, high = -full, full - lsb
    clipped = ((parts < low) | (parts > high)).double().mean()
    out = (torch.round(parts.clamp(low, high) / step) * step).float()
    info = Digitised(full.float(), lsb.float(), noise_lsb.min().float(), clipped.float())
    return torch.view_as_complex(out.contiguous()), info
