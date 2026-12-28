"""Physiological noise of a functional series: fluctuations of the signal in proportion to it.

The noise over the signal of a cell is ``lambda`` of its tissue, so the temporal SNR of images of SNR
``SNR0`` is ``SNR0 / sqrt(1 + (lambda SNR0)^2)`` (Krueger and Glover 2001). Three sources share the
variance. ``low_frequency`` (vasomotion, spontaneous activity, rates of breath and heart) has a 1/f
spectrum below 0.1 Hz and ``respiratory`` one about the breathing rate; both are changes of R2*, so
they grow with the echo time. ``cardiac`` lies about the heart rate and its first harmonic, near CSF
and vessels, whatever the echo time. The rates are those of the patient. Slices sample them at their
own times, so what is faster than the volumes aliases as in a scan.

Each source is a few smooth patterns in space with independent courses, whose squares add up to 1 in
every cell: the variance is exact everywhere. ``functional_values`` holds the sizes and their sources.
Patterns, spectra and the place of the cardiac part are ASSUMPTIONS. SIMULATED data.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io.dispatch import exact_products
from spectramr_io.functional_values import NOISE_RATIOS, NOISE_SHARES, TISSUE_NOISE, Value, value
from spectramr_io.patient_motion import draw_physiology
from spectramr_io.tissue_ops import blur, tissue_mask, with_nuclei

__all__ = ["SOURCES", "NoiseDraw", "PhysiologicalNoise", "draw_noise", "noise_maps"]

SOURCES = ("low_frequency", "respiratory", "cardiac")
#: Sinusoids of a course and plane waves of a pattern.
_TONES, _WAVES = 48, 16
#: Lowest frequency of the slow part, Hz, and the relative width of the lines of breath and heart.
_LOW_HZ, _WIDTH = (0.005, 0.1), (0.1, 0.05)
#: Share of the cardiac variance at twice the heart rate.
_HARMONIC = 0.2
#: Reach of the cardiac part around CSF, mm.
_REACH_MM = 4.0
#: Width of the patterns of breath and heart, mm. Averaged over a region their cycles vanish
#: (10.1016/j.mri.2009.02.004), so they are far smaller than one; the size itself is an ASSUMPTION.
_CYCLE_MM = 5.0


@dataclass(frozen=True)
class PhysiologicalNoise:
    """``ratio`` is the noise over the signal in grey matter; None takes the published one of the
    field, and a name of ``functional_values.NOISE_RATIOS`` one of the two measured at 3 T, which
    disagree. The shares of its variance add up to 1. ``te_ms`` is the echo time ``ratio`` holds at,
    None for half the published T2* of grey matter (45, 30 and 16 ms at 1.5, 3 and 7 T, near the
    40, 30 and 20 ms of the measurement). ``patient_spread`` is the relative standard deviation of
    ``ratio`` between patients, an ASSUMPTION. ``patterns`` per source, ``length_mm`` wide
    those of the slow part and ``cycle_length_mm`` those of breath and heart."""

    ratio: float | str | None = None
    low_frequency: float = NOISE_SHARES["low_frequency"]
    respiratory: float = NOISE_SHARES["respiratory"]
    cardiac: float = NOISE_SHARES["cardiac"]
    te_ms: float | None = None
    patient_spread: float = 0.1
    patterns: int = 3
    length_mm: float = 25.0
    cycle_length_mm: float = _CYCLE_MM

    def __post_init__(self) -> None:
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "ratio" and isinstance(v, str):
                if v not in NOISE_RATIOS:
                    known = tuple(NOISE_RATIOS)
                    raise ValueError(
                        f"PhysiologicalNoise: ratio is a number or one of {known}, got {v!r}"
                    )
            elif v is not None and not (math.isfinite(v) and v >= 0):
                raise ValueError(f"PhysiologicalNoise: {f.name} must be finite and >= 0, got {v}")
        if abs(sum(getattr(self, s) for s in SOURCES) - 1.0) > 1e-6:
            raise ValueError(f"PhysiologicalNoise: the shares of {SOURCES} must add up to 1")
        if (
            not isinstance(self.patterns, int)
            or self.patterns < 1
            or not self.length_mm > 0
            or not self.cycle_length_mm > 0
        ):
            raise ValueError(
                "PhysiologicalNoise: patterns is an int >= 1, length_mm and cycle_length_mm positive"
            )
        if self.te_ms == 0 or self.patient_spread >= 0.5:
            raise ValueError("PhysiologicalNoise: te_ms > 0 and patient_spread < 0.5")


@dataclass(frozen=True)
class NoiseDraw:
    """``weights`` ``(component, slice, h, w)`` in units of the noise ratio of grey matter,
    ``courses`` ``(*times, component)`` of the relative change at ``te_s``; ``of_signal`` marks the
    components that do not depend on the echo time and ``sizes`` is the standard deviation of each
    course."""

    weights: Any
    courses: np.ndarray
    of_signal: tuple[bool, ...]
    sizes: tuple[float, ...]
    te_s: float
    record: dict

    def falls(self, s: int, of_readout: np.ndarray, since: Any) -> Any:
        """``(volume, sample, component)``: the fall of R2*, 1/s, that changes slice ``s`` as its courses
        say. ``courses`` is ``(volume, slice, readout and echo, component)`` here."""
        import torch

        out = torch.as_tensor(self.courses[:, s, :-1][:, of_readout], device=since.device)
        flat = torch.tensor(self.of_signal, dtype=torch.bool, device=since.device)
        return out / torch.where(flat, since[:, None], self.te_s)

    def ratio_map(self, maps: Sequence[Any], te_s: float) -> Any:
        """``(slice, ny, nx)``: the standard deviation of a voxel over its signal at ``te_s``, its
        cells weighed by their proton density."""
        import torch

        pd = torch.stack([m.pd for m in maps])
        pool = lambda v: torch.nn.functional.avg_pool2d(v, maps[0].oversample)  # noqa: E731
        size = [1.0 if flat else te_s / self.te_s for flat in self.of_signal]
        size = pd.new_tensor(np.asarray(size) * self.sizes)
        mean = pool(self.weights * pd) / pool(pd).clamp_min(1e-6)
        with exact_products(mean):
            return torch.einsum("q,qzyx->zyx", size**2, mean**2).sqrt()


def spread_factor(relative: float, z: Any) -> Any:
    """A positive factor of mean 1 and relative standard deviation ``relative`` (log-normal)."""
    sigma = math.sqrt(math.log1p(relative**2))
    return np.exp(sigma * np.asarray(z) - 0.5 * sigma**2)


def _course(f: np.ndarray, turns: np.ndarray, size: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Sinusoids of variance ``size**2 / 2`` each."""
    return np.cos(2 * math.pi * (times[..., None] * f + turns)) @ size


def _frequencies(source: str, u: np.ndarray, z: np.ndarray, body: Any) -> tuple[Any, Any]:
    """Frequency and amplitude of the tones of ``source``, of unit variance together."""
    size = np.full(_TONES, math.sqrt(2.0 / _TONES))
    if source == "low_frequency":  # evenly spread in log f: a spectrum of 1/f
        low, high = _LOW_HZ
        return low * (high / low) ** u, size
    if source == "respiratory":
        return (1.0 + _WIDTH[0] * z) / body.breathing.period_s, size
    f = (1.0 + _WIDTH[1] * z) * 1e3 / body.heartbeat.rr_ms
    second = np.arange(_TONES) % 4 == 3
    f = np.where(second, 2.0 * f, f)
    share = np.where(second, _HARMONIC / second.sum(), (1.0 - _HARMONIC) / (~second).sum())
    return f, np.sqrt(2.0 * share)


def noise_maps(maps: Sequence[Any], source: str) -> Any:
    """``(slice, h, w)``: the noise of ``source`` in units of that of grey matter. Its mean square
    over each tissue is that of ``TISSUE_NOISE``."""
    import torch

    out = torch.stack([torch.zeros_like(m.pd) for m in maps])
    if source == "cardiac":
        step = maps[0].fov_mm[0] / maps[0].pd.shape[0], maps[0].fov_mm[1] / maps[0].pd.shape[1]
        wet = torch.stack([tissue_mask(m, "csf", "ventricle") for m in maps])
        near = torch.stack([blur(w, [_REACH_MM / v for v in step]) for w in wet])
        # Beside CSF and vessels; a little everywhere.
        place = 0.1 + near
    for name, size in with_nuclei(TISSUE_NOISE).items():
        cells = torch.stack([tissue_mask(m, name) for m in maps])
        if source != "cardiac":
            out = torch.where(cells, size, out)
            continue
        mean = (place * cells).sum() / cells.sum().clamp_min(1)
        out = torch.where(cells, size * (place / mean.clamp_min(1e-6)).sqrt(), out)
    return out


def _patterns(maps: Sequence[Any], z_mm: Sequence[float], count: int, length: float, g: Any) -> Any:
    """``(count, slice, h, w)``: smooth random patterns whose squares add up to 1 in every cell."""
    import torch

    pd = maps[0].pd
    k = torch.randn((count, _WAVES, 3), generator=g, dtype=torch.float64) / (2 * math.pi * length)
    turn = torch.rand((count, _WAVES), generator=g, dtype=torch.float64)
    axis = lambda n, fov: (torch.arange(n, dtype=torch.float64) + 0.5 - n / 2) * fov / n  # noqa: E731
    y, x = (axis(n, f) for n, f in zip(pd.shape, maps[0].fov_mm, strict=True))
    z = torch.tensor(list(z_mm), dtype=torch.float64)
    on = lambda t: t.to(pd.device)  # noqa: E731
    wave = lambda at, i: 2 * math.pi * on(at)[:, None, None] * on(k[..., i])  # noqa: E731
    # cos(a + b + c) as the real part of a product of one factor per axis.
    turning = lambda a: torch.polar(torch.ones_like(a), a)  # noqa: E731
    ez, ey, ex = (
        turning(wave(z, 0) + 2 * math.pi * on(turn)),
        turning(wave(y, 1)),
        turning(wave(x, 2)),
    )
    out = torch.einsum("zpw,ypw,xpw->pzyx", ez, ey, ex).real
    return (out / out.square().sum(0).sqrt().clamp_min(1e-9)).float()


def _source(ratio: float | str | None, field_t: float) -> Value | None:
    """The measurement ``ratio`` stands for at ``field_t``; None for a number of the caller."""
    if ratio is None:
        return value("noise_ratio", field_t)
    if not isinstance(ratio, str):
        return None
    at, size, doi = NOISE_RATIOS[ratio]
    if abs(field_t - at) > 0.05 * at:
        raise ValueError(f"PhysiologicalNoise: {ratio} was measured at {at} T, not at {field_t}")
    return Value(size, "measured", (doi,))


def draw_noise(
    noise: PhysiologicalNoise, maps: Sequence[Any], z_mm: Sequence[float], times_s: Any, seed: int
) -> NoiseDraw:
    """The draw of ``seed`` for the slices ``maps`` at the heights ``z_mm``, at ``times_s``."""
    import torch

    field = float(maps[0].field_t)
    source = _source(noise.ratio, field)
    te_ms = (
        0.5 * value("t2_star_cortical_grey", field).value if noise.te_ms is None else noise.te_ms
    )
    g = torch.Generator().manual_seed(_native.derive_seed(int(seed), "physiological_noise", []))
    draw = lambda *s: torch.randn(s, generator=g, dtype=torch.float64).numpy()  # noqa: E731
    even = lambda *s: torch.rand(s, generator=g, dtype=torch.float64).numpy()  # noqa: E731
    ratio = float(noise.ratio) if source is None else source.value
    ratio *= float(spread_factor(noise.patient_spread, np.clip(draw(1)[0], -2, 2)))
    body, times = draw_physiology(int(seed)), np.asarray(times_s, dtype=np.float64)
    weights, courses, of_signal, sizes = [], [], [], []
    for name in SOURCES:
        share = float(getattr(noise, name))
        tones = [
            (*_frequencies(name, even(_TONES), draw(_TONES), body), even(_TONES))
            for _ in range(noise.patterns)
        ]
        wide = noise.length_mm if name == "low_frequency" else noise.cycle_length_mm
        patterns = _patterns(maps, z_mm, noise.patterns, wide, g)
        if not share * ratio:
            continue
        weights.append(patterns * noise_maps(maps, name))
        size = ratio * math.sqrt(share)
        courses += [size * _course(f, turns, amp, times) for f, amp, turns in tones]
        sizes += [size] * noise.patterns
        of_signal += [name == "cardiac"] * noise.patterns
    shape = (0, len(maps), *maps[0].pd.shape)
    return NoiseDraw(
        weights=torch.cat(weights) if weights else maps[0].pd.new_zeros(shape),
        courses=np.stack(courses, -1) if courses else np.zeros((*times.shape, 0)),
        of_signal=tuple(of_signal), sizes=tuple(sizes), te_s=te_ms * 1e-3,
        record={
            "ratio": ratio, "te_ms": te_ms, "tissue": dict(TISSUE_NOISE),
            "status": "given" if source is None else source.status,
            "doi": () if source is None else source.doi,
        },
    )  # fmt: skip
