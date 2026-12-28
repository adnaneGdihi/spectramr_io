"""Research estimates of nerve stimulation and RF exposure of a gradient or RF waveform.

**Not a safety check. Nothing here clears a sequence for use on a person or an animal.** The models
are simplified, the hardware numbers are the caller's and are not verified, and only the scanner's own
monitor, run with its manufacturer's model of its own coils, decides what may be played.

Tensors stay on their device (CPU or CUDA)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from spectramr_io.nuclei import GAMMA_HZ_PER_T

if TYPE_CHECKING:
    from spectramr_io.pulseq import PulseqSequence

__all__ = ["SafeAxis", "iec_pns", "rf_exposure", "safe_pns", "sequence_rf_exposure"]

#: IEC 60601-2-33 default for whole-body gradients, dB/dt = rheobase (1 + chronaxie / duration), as
#: quoted by secondary literature (not checked against the standard's text).
_RHEOBASE_T_S = 20.0
_CHRONAXIE_S = 0.36e-3
_MODES = {"normal": 0.8, "first_level": 1.0}
_UT_PER_HZ = 1e6 / GAMMA_HZ_PER_T


@dataclass(frozen=True)
class SafeAxis:
    """The SAFE parameters of one gradient axis of one scanner: three filter time constants, their
    weights (sum 1), the stimulation limit in T/m/s and the gradient scale. There are no defaults:
    they describe a coil, and a manufacturer's are confidential to its owner."""

    tau_ms: tuple[float, float, float]
    weights: tuple[float, float, float]
    stim_limit_t_m_s: float
    g_scale: float

    def __post_init__(self) -> None:
        values = (*self.tau_ms, *self.weights, self.stim_limit_t_m_s, self.g_scale)
        if (
            len(self.tau_ms) != 3
            or len(self.weights) != 3
            or not all(math.isfinite(v) for v in values)
        ):
            raise ValueError(f"SafeAxis needs three finite time constants and weights: {self}")
        if min(*self.tau_ms, self.stim_limit_t_m_s, self.g_scale) <= 0 or min(self.weights) < 0:
            raise ValueError(f"SafeAxis: times, limit and scale must be positive: {self}")
        if abs(sum(self.weights) - 1.0) > 1e-3:
            raise ValueError(f"SafeAxis: the weights must sum to 1, got {sum(self.weights)}")


def _slew(grad_t_m: Any, dt_s: float) -> Any:
    """``(n - 1, 3)`` float64 slew rates in T/m/s of an ``(n, 3)`` waveform that starts at 0."""
    import torch

    if not isinstance(grad_t_m, torch.Tensor) or grad_t_m.ndim != 2 or grad_t_m.shape[1] != 3:
        raise ValueError("the gradient must be an (n, 3) tensor in T/m")
    if len(grad_t_m) < 2 or not (math.isfinite(dt_s) and dt_s > 0):
        raise ValueError("the gradient needs two samples and dt_s a positive number")
    g = grad_t_m.double()
    start, finite = bool(g[0].abs().max() > 0), bool(torch.isfinite(g).all())
    if start or not finite:
        raise ValueError("the gradient must be finite and start at 0")
    return g.diff(dim=0) / dt_s


def _low_pass(x: Any, tau_s: float, dt_s: float) -> Any:
    """``y_i = a x_i + (1 - a) y_{i-1}``, ``a = dt / (tau + dt)``, of each column, by convolution
    with the filter's impulse response."""
    import torch

    n = len(x)
    a = dt_s / (tau_s + dt_s)
    k = torch.arange(n, dtype=torch.float64, device=x.device)
    response = a * torch.exp(k * math.log1p(-a))
    size = 2 * n
    spectrum = torch.fft.rfft(x, size, dim=0) * torch.fft.rfft(response, size)[:, None]
    return torch.fft.irfft(spectrum, size, dim=0)[:n]


def safe_pns(grad_t_m: Any, dt_s: float, hardware: Mapping[str, SafeAxis]) -> dict[str, Any]:
    """The SAFE estimate of nerve stimulation (Hebrank and Gebhardt, Proc. ISMRM 2000): per axis
    ``(a1 |L1 s| + a2 L2 |s| + a3 |L3 s|) / limit * g_scale``, ``s`` the slew rate and ``L`` first
    order low-pass filters.

    ``grad_t_m`` is ``(n, 3)`` in T/m on a raster ``dt_s``, x y z of the gradient coil.
    ``percent`` ``(n - 1, 3)`` is each axis's share of its limit, ``total`` ``(n - 1,)`` their root
    sum of squares. **A research estimate; it clears nothing for use on people.**"""
    import torch

    if not isinstance(hardware, Mapping) or set(hardware) != {"x", "y", "z"}:
        raise ValueError("hardware must give a SafeAxis for x, y and z; there is no default")
    if not all(isinstance(v, SafeAxis) for v in hardware.values()):
        raise ValueError("hardware must map each axis to a SafeAxis")
    s = _slew(grad_t_m, dt_s)
    out = []
    for i, name in enumerate("xyz"):
        axis = hardware[name]
        one = s[:, i : i + 1]
        terms = [
            _low_pass(one, axis.tau_ms[0] * 1e-3, dt_s).abs(),
            _low_pass(one.abs(), axis.tau_ms[1] * 1e-3, dt_s),
            _low_pass(one, axis.tau_ms[2] * 1e-3, dt_s).abs(),
        ]
        mixed = sum(w * t for w, t in zip(axis.weights, terms, strict=True))
        out.append(mixed[:, 0] * (axis.g_scale * 100.0 / axis.stim_limit_t_m_s))
    percent = torch.stack(out, dim=1)
    return {"percent": percent, "total": percent.square().sum(1).sqrt()}


def iec_pns(grad_t_m: Any, dt_s: float, *, reach_m: float, mode: str = "normal") -> dict[str, Any]:
    """The hyperbolic stimulation limit of IEC 60601-2-33, ``20 T/s (1 + 0.36 ms / d)``, taken 80%
    in ``normal`` and whole in ``first_level`` mode, against ``dB/dt = slew * reach_m``.

    ``reach_m`` is the caller's: the largest field change per gradient at the patient, T per (T/m),
    a property of the coil. Each run of one slew sign is one stimulus, of duration
    ``d = |change| / largest slew``. ``percent`` ``(n - 1, 3)`` of the limit is held over the run;
    ``total`` is the root sum of squares of the axes. **A research estimate from default values; it
    clears nothing for use on people.**"""
    import torch

    if mode not in _MODES:
        raise ValueError(f"unknown mode {mode!r}; known: {sorted(_MODES)}")
    if not (math.isfinite(reach_m) and reach_m > 0):
        raise ValueError(f"reach_m must be a positive length, got {reach_m}")
    s = _slew(grad_t_m, dt_s)
    percent = torch.zeros_like(s)
    for i in range(3):
        one = s[:, i]
        sign = one.sign()
        new = torch.ones_like(sign, dtype=torch.long)
        new[1:] = (sign[1:] != sign[:-1]).long()
        run = new.cumsum(0) - 1
        zeros = one.new_zeros(len(one))
        peak = zeros.scatter_reduce(0, run, one.abs(), "amax", include_self=True)
        change = zeros.scatter_add(0, run, one.abs() * dt_s)
        duration = change / peak.clamp_min(1e-30)
        limit = _MODES[mode] * _RHEOBASE_T_S * (1 + _CHRONAXIE_S / duration.clamp_min(1e-30))
        share = torch.where(peak > 0, 100.0 * peak * reach_m / limit, zeros)
        percent[:, i] = share[run]
    return {"percent": percent, "total": percent.square().sum(1).sqrt()}


def rf_exposure(rf_hz: Any, dt_s: float, *, period_s: float) -> dict[str, Any]:
    """``energy_ut2_s``, the integral of ``|B1+|^2`` of the RF samples ``rf_hz`` (gamma B1 / 2 pi), and
    ``b1rms_ut``, its root mean square over ``period_s`` (a repetition, or an averaging window).

    Relative RF heating at one field and one coil and patient. **It is not SAR**, which needs the
    electric field in the body, and it clears nothing for use on people."""
    import torch

    if not isinstance(rf_hz, torch.Tensor) or rf_hz.ndim != 1 or not len(rf_hz):
        raise ValueError("rf_hz must be a non-empty 1-D tensor in Hz")
    if not (math.isfinite(dt_s) and dt_s > 0 and math.isfinite(period_s)):
        raise ValueError("dt_s and period_s must be positive numbers")
    if period_s < len(rf_hz) * dt_s * (1 - 1e-9):
        raise ValueError("period_s is shorter than the RF samples")
    energy = (rf_hz.abs().double() * _UT_PER_HZ).square().sum() * dt_s
    return {"energy_ut2_s": energy, "b1rms_ut": (energy / period_s).sqrt()}


def sequence_rf_exposure(
    sequence: PulseqSequence, *, period_s: float | None = None
) -> dict[str, float]:
    """:func:`rf_exposure` of every RF pulse of ``sequence`` as designed, over ``period_s`` (by
    default the sequence's duration), and the number of ``pulses``. Its warnings apply."""
    from spectramr_io import _native

    period = sequence.duration_s if period_s is None else period_s
    pulses = _native.sequence_pulses(sequence.native)
    if not (math.isfinite(period) and period >= sum(float(p["dt_s"].sum()) for p in pulses) > 0):
        raise ValueError(f"the sequence plays no RF, or more than {period} s of it")
    hz2_s = sum(float(((p["re"] ** 2 + p["im"] ** 2) * p["dt_s"]).sum()) for p in pulses)
    energy = hz2_s * _UT_PER_HZ**2
    return {"energy_ut2_s": energy, "b1rms_ut": math.sqrt(energy / period), "pulses": len(pulses)}
