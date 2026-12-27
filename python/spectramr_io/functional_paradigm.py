"""What the brain of a functional experiment does: a task paradigm or resting-state fluctuations,
and the haemodynamic response that turns neural activity into a change of R2*.

A response is normalised so that sustained activity of weight 1 reaches 1. Courses are evaluated on
the host at any time. Every default is an ASSUMPTION, not a measurement. SIMULATED data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["HRF", "Events", "Rest", "blocks", "hrf_kernel", "region_courses", "task_response"]

#: Step of the time grid on which events are convolved, s.
DT = 0.05
#: Sinusoids of one resting-state fluctuation.
_TONES = 32


@dataclass(frozen=True)
class Events:
    """One condition: onsets and durations in s from the start of the first volume, and the weight
    of each event (one number for all). An event shorter than :data:`DT` lasts that long."""

    onsets_s: tuple[float, ...]
    durations_s: tuple[float, ...]
    weights: float | tuple[float, ...] = 1.0

    def __post_init__(self) -> None:
        onsets = tuple(float(v) for v in self.onsets_s)
        durations = tuple(float(v) for v in self.durations_s)
        given = self.weights
        weights = (float(given),) * len(onsets) if np.isscalar(given) else tuple(map(float, given))
        if not len(onsets) == len(durations) == len(weights):
            raise ValueError("Events: onsets_s, durations_s and weights differ in length")
        if not all(map(math.isfinite, (*onsets, *durations, *weights))) or any(
            d < 0 for d in durations
        ):
            raise ValueError("Events: every value must be finite and durations at least 0")
        object.__setattr__(self, "onsets_s", onsets)
        object.__setattr__(self, "durations_s", durations)
        object.__setattr__(self, "weights", weights)


def blocks(*, on_s: float, off_s: float, count: int, start_s: float | None = None) -> Events:
    """``count`` blocks of ``on_s`` after ``off_s`` of rest each; the first starts at ``start_s``
    (default ``off_s``)."""
    start = off_s if start_s is None else start_s
    return Events(tuple(start + i * (on_s + off_s) for i in range(count)), (on_s,) * count)


@dataclass(frozen=True)
class HRF:
    """A double gamma: a response of mean ``response_delay_s`` minus ``undershoot_ratio`` times one
    of mean ``undershoot_delay_s``. ``spread`` is the relative standard deviation of the two delays
    between patients and regions. All values are ASSUMPTIONS."""

    response_delay_s: float = 6.0
    undershoot_delay_s: float = 16.0
    response_dispersion_s: float = 1.0
    undershoot_dispersion_s: float = 1.0
    undershoot_ratio: float = 1.0 / 6.0
    spread: float = 0.1
    length_s: float = 32.0

    def __post_init__(self) -> None:
        positive = (
            self.response_delay_s, self.undershoot_delay_s, self.response_dispersion_s,
            self.undershoot_dispersion_s, self.length_s,
        )  # fmt: skip
        if not all(v > 0 for v in positive) or not 0 <= self.undershoot_ratio < 1:
            raise ValueError(f"HRF: delays must be positive and undershoot_ratio in [0, 1): {self}")
        if not 0 <= self.spread < 0.5:
            raise ValueError(f"HRF: spread must be in [0, 0.5), got {self.spread}")


@dataclass(frozen=True)
class Rest:
    """Resting state: ``networks`` slow fluctuations in ``band_hz``, each shared by
    ``regions_per_network`` regions (default 2) whose courses correlate by ``correlation`` within a
    network. The fluctuations of two networks correlate by ``between``, below 0 for networks that
    oppose each other, so their regions by ``correlation * between``. All ASSUMPTIONS.
    The amplitude of a region is the standard deviation of its change of R2*."""

    networks: int = 2
    regions_per_network: int | None = None
    correlation: float = 0.7
    band_hz: tuple[float, float] = (0.01, 0.1)
    between: float = 0.0

    def __post_init__(self) -> None:
        low, high = self.band_hz
        if self.networks < 1 or self.per_network < 1:
            raise ValueError(f"Rest: needs at least one network and region, got {self}")
        if not 0 <= self.correlation <= 1 or not 0 < low < high:
            raise ValueError(f"Rest: correlation in [0, 1] and 0 < low < high: {self}")
        # Below this no such correlation matrix exists.
        low, high = (-1.0 / (self.networks - 1), 1.0) if self.networks > 1 else (0.0, 0.0)
        if not low <= self.between <= high:
            raise ValueError(f"Rest: between must be in [{low:.3g}, {high:.3g}] here: {self}")

    @property
    def per_network(self) -> int:
        return 2 if self.regions_per_network is None else self.regions_per_network

    def correlations(self, conditions: list[int]) -> np.ndarray:
        """``(region, region)``: how the courses of regions of the networks ``conditions`` correlate."""
        of = np.asarray(conditions)
        out = self.correlation * np.where(of[:, None] == of, 1.0, self.between)
        np.fill_diagonal(out, 1.0)
        return out


def hrf_kernel(hrf: HRF, delays: tuple[float, float] | None = None) -> np.ndarray:
    """The response on the grid of :data:`DT`, of unit sum."""
    t = np.arange(0.0, hrf.length_s, DT)
    first, second = delays or (hrf.response_delay_s, hrf.undershoot_delay_s)

    def gamma(mean: float, dispersion: float) -> np.ndarray:
        shape = mean / dispersion
        out = np.zeros_like(t)
        x = t[1:] / dispersion
        out[1:] = np.exp((shape - 1) * np.log(x) - x - math.lgamma(shape)) / dispersion
        return out

    h = gamma(first, hrf.response_dispersion_s) - hrf.undershoot_ratio * gamma(
        second, hrf.undershoot_dispersion_s
    )
    return h / h.sum()


def task_response(events: Events, kernel: np.ndarray, times_s: Any) -> np.ndarray:
    """The response to ``events`` at ``times_s``."""
    times = np.asarray(times_s, dtype=np.float64)
    first = min(0.0, min(events.onsets_s, default=0.0))
    ends = [o + d for o, d in zip(events.onsets_s, events.durations_s, strict=True)]
    last = max([float(times.max()), *ends])
    n = math.ceil((last - first) / DT) + 2
    neural = np.zeros(n)
    for onset, duration, weight in zip(
        events.onsets_s, events.durations_s, events.weights, strict=True
    ):
        low = round((onset - first) / DT)
        neural[low : low + max(1, round(duration / DT))] += weight
    response = np.convolve(neural, kernel)[:n]
    # Cell i holds the activity of [i, i + 1) and the kernel samples whole steps.
    at = first + DT * (np.arange(n) + 0.5)
    return np.interp(times, at, response, left=0.0)


def _tones(generator: Any, band: tuple[float, float], times: np.ndarray) -> np.ndarray:
    """A fluctuation of unit variance whose frequencies lie in ``band``."""
    import torch

    draws = torch.rand((2, _TONES), generator=generator, dtype=torch.float64).numpy()
    f = band[0] + (band[1] - band[0]) * draws[0]
    angle = 2 * math.pi * (times[..., None] * f + draws[1])
    return math.sqrt(2.0 / _TONES) * np.cos(angle).sum(-1)


def region_courses(
    paradigm: Any, hrf: HRF, conditions: list[int], times_s: Any, seed: int, delay_s: float = 0.0
) -> np.ndarray:
    """``(*times_s.shape, region)``: the course of each region, in units of its amplitude.
    ``conditions[q]`` is the condition (task) or network (rest) that region ``q`` follows. The same
    seed gives the same courses at any times; they come ``delay_s`` later."""
    import torch

    times = np.asarray(times_s, dtype=np.float64) - delay_s
    g = torch.Generator().manual_seed(int(seed))
    out = np.zeros((*times.shape, len(conditions)))
    if isinstance(paradigm, Rest):
        shared = [_tones(g, paradigm.band_hz, times) for _ in range(paradigm.networks)]
        share = paradigm.correlation
        if paradigm.between:
            # The square root of the correlation matrix of the networks.
            matrix = np.full((paradigm.networks,) * 2, paradigm.between)
            np.fill_diagonal(matrix, 1.0)
            size, axes = np.linalg.eigh(matrix)
            mix = (axes * np.sqrt(size.clip(0.0))) @ axes.T
            shared = list(np.tensordot(mix, np.stack(shared), 1))
        for q, network in enumerate(conditions):
            own = _tones(g, paradigm.band_hz, times)
            out[..., q] = math.sqrt(share) * shared[network] + math.sqrt(1 - share) * own
        return out
    for q, condition in enumerate(conditions):
        z = torch.randn(2, generator=g, dtype=torch.float64).clamp(-2, 2).tolist()
        delays = (
            hrf.response_delay_s * (1 + hrf.spread * z[0]),
            hrf.undershoot_delay_s * (1 + hrf.spread * z[1]),
        )
        out[..., q] = task_response(paradigm[condition], hrf_kernel(hrf, delays), times)
    return out
