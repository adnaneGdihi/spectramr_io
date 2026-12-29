"""The response of a receiver over its band: a resonant coil and a filter colour the noise. SIMULATED.

``ScannerCondition(receive_band=ReceiveBand(...))``. The noise of a scan is white by default. A tuned coil passes the middle
of the band more than its edges, and so does a decimation filter that is not flat, so neighbouring samples are correlated.
At low field the band is a large share of the carrier: 40 kHz about 2 MHz, where a coil of quality 100 has 2.2 times the noise
in the middle of the band.

``H(f) = F(f) / (1 - 2i Q (f - detuning) / f0)`` with ``|F|^2 = 1 / (1 + (2 f / filter_hz)^(2 order))``, ``f0`` the carrier
and ``f`` counted from it. ``H`` is scaled to a mean power of 1 over the band, so ``noise_std`` stays the noise of a sample.
A sample at time ``t`` holds a frequency ``f`` as ``exp(-2 pi i f t)``, as everywhere in the samples of a scan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from spectramr_io.nuclei import GAMMA_HZ_PER_T

__all__ = ["ReceiveBand"]

#: Points of the band that the covariance is summed over, and the samples whose exact covariance factor is taken: later
#: samples have the correlation of the last one, which no longer sees the start of the readout.
_POINTS, _EXACT = 1 << 16, 1024
#: Samples that hold the first and the last value of a readout while the filter settles, and settling times in it.
_HOLD, _SETTLE = 32, 16


@dataclass(frozen=True)
class ReceiveBand:
    """``coil_q`` is the loaded quality of the coil and ``detuning_hz`` its resonance from the carrier. ``filter_hz`` is the full
    width at which the filter passes half the power and ``filter_order`` its steepness (Butterworth, without a delay).
    ``signal`` puts the response on the signal as well, as a coil does: the image is shaded along the read axis and, by the
    delay of the resonance, its echo comes later. All values are inputs."""

    coil_q: float | None = None
    detuning_hz: float = 0.0
    filter_hz: float | None = None
    filter_order: int = 4
    signal: bool = False

    def __post_init__(self) -> None:
        for name in ("coil_q", "filter_hz"):
            v = getattr(self, name)
            if v is not None and not (math.isfinite(v) and v > 0):
                raise ValueError(f"ReceiveBand.{name} must be positive or None, got {v!r}")
        if self.coil_q is None and self.filter_hz is None:
            raise ValueError("ReceiveBand needs coil_q, filter_hz or both")
        if not math.isfinite(self.detuning_hz) or (self.detuning_hz and self.coil_q is None):
            raise ValueError("ReceiveBand.detuning_hz must be finite and needs a coil_q")
        order = self.filter_order
        if isinstance(order, bool) or not isinstance(order, int) or not 1 <= order <= 20:
            raise ValueError(f"ReceiveBand.filter_order must be an int in [1, 20], got {order!r}")
        if not isinstance(self.signal, bool):
            raise TypeError(f"ReceiveBand.signal must be a bool, got {self.signal!r}")

    def _raw(self, f_hz: Any, field_t: float) -> Any:
        f = np.asarray(f_hz, dtype=np.float64)
        out = np.ones(f.shape, np.complex128)
        if self.coil_q is not None:
            x = 2.0 * self.coil_q * (f - self.detuning_hz) / (GAMMA_HZ_PER_T * float(field_t))
            out = out / (1.0 - 1j * x)
        if self.filter_hz is not None:
            out = out / np.sqrt(1.0 + (2.0 * f / self.filter_hz) ** (2 * self.filter_order))
        return out

    def response(self, f_hz: Any, dwell_s: float, field_t: float) -> Any:
        """``H`` complex128 at ``f_hz`` from the carrier, of samples ``dwell_s`` apart."""
        return self._raw(f_hz, field_t) / math.sqrt(self._power(dwell_s, field_t).mean())

    def _power(self, dwell_s: float, field_t: float) -> Any:
        f = ((np.arange(_POINTS) + 0.5) / _POINTS - 0.5) / float(dwell_s)
        return np.abs(self._raw(f, field_t)) ** 2

    def correlation(self, lags: int, dwell_s: float, field_t: float) -> Any:
        """``E[n(t + m dwell) n*(t)]`` of the noise for ``m < lags``, complex128; 1 at ``m = 0``."""
        power = self._power(dwell_s, field_t)
        # sum_j S_j exp(-2 pi i f_j m dwell), with f_j dwell = (j + 1/2) / P - 1/2.
        m = np.arange(int(lags))
        turn = np.exp(-2j * np.pi * m * (0.5 / _POINTS - 0.5))
        return np.fft.fft(power / power.sum())[m % _POINTS] * turn

    def record(self) -> dict[str, Any]:
        """What a scan says about it."""
        return {n: getattr(self, n) for n in self.__dataclass_fields__}


@lru_cache(maxsize=8)
def _factor(band: ReceiveBand, n: int, dwell_s: float, field_t: float) -> Any:
    """The lower ``L`` ``(n, n)`` complex128 with ``L L^H`` the covariance of ``n`` samples in a row."""
    r = band.correlation(n, dwell_s, field_t)
    lag = np.arange(n)[:, None] - np.arange(n)[None]
    matrix = np.where(lag >= 0, r[np.abs(lag)], r[np.abs(lag)].conj())
    # A band edge that passes nothing leaves the matrix singular to rounding.
    matrix[np.diag_indices(n)] += 1e-9
    return np.linalg.cholesky(matrix)


def _coloured(noise: Any, factor: Any) -> Any:
    """White ``noise`` ``(..., sample)`` complex128 with the covariance of ``factor``, continued beyond its size."""
    import torch

    n, k = noise.shape[-1], factor.shape[0]
    head = noise[..., :k] @ factor.mT
    if n <= k:
        return head
    size = n + k
    spectrum = torch.fft.fft(noise, n=size) * torch.fft.fft(factor[-1].flip(0), n=size)
    return torch.cat([head, torch.fft.ifft(spectrum)[..., k:n]], -1)


def _filtered(signal: Any, band: ReceiveBand, dwell_s: float, field_t: float) -> Any:
    """``signal`` ``(..., sample)`` complex128 through ``band``. Its ends are held while the filter settles."""
    import torch

    settling = 0.0
    if band.coil_q is not None:
        settling = _SETTLE * band.coil_q / (math.pi * GAMMA_HZ_PER_T * float(field_t)) / dwell_s
    hold = _HOLD + math.ceil(settling)
    shape = (*signal.shape[:-1], hold)
    ends = [signal[..., i : i + 1 or None].expand(shape) for i in (0, -1)]
    padded = torch.cat([ends[0], signal, ends[1]], -1)
    # A frequency f is exp(-2 pi i f t): the bin j of the usual transform is that of -f.
    f = -np.fft.fftfreq(padded.shape[-1], dwell_s)
    h = torch.from_numpy(band.response(f, dwell_s, field_t)).to(signal.device)
    return torch.fft.ifft(torch.fft.fft(padded) * h)[..., hold : hold + signal.shape[-1]]


def _per_length(samples: Any, clock: Any, change: Any) -> Any:
    """``change(rows (coil, readout, sample) complex128, dwell_s)`` of the readouts of each length and dwell time."""
    import torch

    start = np.concatenate([[0], np.cumsum(clock.samples)[:-1]])
    kinds = np.stack([clock.samples, np.rint(clock.dwell_s * 1e12).astype(np.int64)])
    distinct, of = np.unique(kinds, axis=1, return_inverse=True)
    out = samples.clone()
    for i, n in enumerate(distinct[0]):
        rows = np.flatnonzero(of.reshape(-1) == i)
        at = torch.from_numpy(start[rows][:, None] + np.arange(n)).to(samples.device)
        got = change(samples[:, at].to(torch.complex128), float(clock.dwell_s[rows[0]]))
        out[:, at] = got.to(samples.dtype)
    return out


def coloured(noise: Any, band: ReceiveBand, clock: Any, field_t: float) -> Any:
    """White ``noise`` ``(coil, sample)`` of the readouts of ``clock`` as ``band`` leaves it."""
    import torch

    from spectramr_io.dispatch import exact_products

    def change(rows: Any, dwell_s: float) -> Any:
        factor = _factor(band, min(rows.shape[-1], _EXACT), dwell_s, float(field_t))
        return _coloured(rows, torch.from_numpy(factor).to(rows.device))

    with exact_products(noise):
        return _per_length(noise, clock, change)


def received(signal: Any, band: ReceiveBand, clock: Any, field_t: float) -> Any:
    """The noise-free ``signal`` ``(coil, sample)`` as ``band`` passes it, if it acts on the signal."""
    if not band.signal:
        return signal
    return _per_length(signal, clock, lambda rows, dwell: _filtered(rows, band, dwell, field_t))
