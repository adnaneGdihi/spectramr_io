"""What a receiver picks up that no spin sent: carriers, mains harmonics and spikes. SIMULATED.

``ScannerCondition(interference=Interference(lines=(InterferenceLine(8330.0, 0.6),), seed=1))``. A line is a tone at a fixed
frequency from the carrier of the scanner. It runs by the clock of the scan (``readout_clock``), so where it lies in the
image follows from the dwell time, the TR and the phases of the receiver: along the read axis at its frequency over the
bandwidth of a voxel, along the phase axis at its phase from line to line, or smeared where that is random or RF spoiling
turns the receiver. The degradation of the same name draws tones on a finished k-space, without a sequence.

Strengths are relative to the noise that the scan states, whether or not noise is added.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io import _native

__all__ = ["Interference", "InterferenceLine", "Spikes", "mains_lines"]

#: How the phase of a line goes from one excitation to the next.
PHASES = ("scan", "shot")


def _coils(name: str, given: Any) -> tuple[complex, ...] | None:
    if given is None:
        return None
    out = tuple(complex(*v) if isinstance(v, (list, tuple)) else complex(v) for v in given)
    if not out or not all(map(cmath.isfinite, out)):
        raise ValueError(f"{name}.coils needs one finite factor a coil, got {given!r}")
    return out


def _strength(name: str, v: float) -> None:
    if not (math.isfinite(v) and v >= 0):
        raise ValueError(f"{name}.strength must not be negative, got {v!r}")


@dataclass(frozen=True)
class InterferenceLine:
    """A tone at ``frequency_hz`` from the carrier, whose frequency moves by ``drift_hz_per_s``. ``strength`` is its amplitude
    over the rms noise of a sample (of both components): ``n`` samples of it give ``strength^2 n`` times the mean power of the noise.
    ``phase="scan"`` keeps one phase through the scan, ``"shot"`` draws one per excitation, as of a source that is switched. ``coils``
    is the coupling into each coil, 1 for all by default."""

    frequency_hz: float
    strength: float
    drift_hz_per_s: float = 0.0
    phase: str = "scan"
    coils: tuple[complex, ...] | None = None

    def __post_init__(self) -> None:
        _strength("InterferenceLine", self.strength)
        if not (math.isfinite(self.frequency_hz) and math.isfinite(self.drift_hz_per_s)):
            raise ValueError("InterferenceLine: frequency_hz and drift_hz_per_s must be finite")
        if self.phase not in PHASES:
            raise ValueError(f"InterferenceLine.phase must be one of {PHASES}, got {self.phase!r}")
        object.__setattr__(self, "coils", _coils("InterferenceLine", self.coils))


@dataclass(frozen=True)
class Spikes:
    """Discharges, ``per_second`` of open receiver on average: each puts ``strength`` times the rms noise of a sample, with a
    phase of its own, on the one sample it falls in."""

    per_second: float
    strength: float
    coils: tuple[complex, ...] | None = None

    def __post_init__(self) -> None:
        _strength("Spikes", self.strength)
        if not (math.isfinite(self.per_second) and self.per_second >= 0):
            raise ValueError(f"Spikes.per_second must not be negative, got {self.per_second!r}")
        object.__setattr__(self, "coils", _coils("Spikes", self.coils))


def mains_lines(
    centre_hz: float, strength: float, *, mains_hz: float = 50.0, harmonics: int = 3,
    decay: float = 0.5, **line: Any,
) -> tuple[InterferenceLine, ...]:  # fmt: skip
    """A carrier at ``centre_hz`` that the mains modulate: the line itself and ``harmonics`` on either side, ``mains_hz`` apart,
    each ``decay`` times as strong as the one before. ``line`` goes to every :class:`InterferenceLine`."""
    if isinstance(harmonics, bool) or not isinstance(harmonics, int) or harmonics < 0:
        raise ValueError(f"mains_lines: harmonics must be an int of 0 or more, got {harmonics!r}")
    if not (math.isfinite(mains_hz) and mains_hz > 0 and 0 <= decay <= 1):
        raise ValueError("mains_lines: mains_hz must be positive and decay in [0, 1]")
    return tuple(
        InterferenceLine(centre_hz + n * mains_hz, strength * decay ** abs(n), **line)
        for n in range(-harmonics, harmonics + 1)
    )


@dataclass(frozen=True)
class Interference:
    """``lines`` and ``spikes`` of one scan. ``seed`` draws the phase of each line and the spikes: give every scan its own."""

    seed: int
    lines: Sequence[InterferenceLine] = ()
    spikes: Spikes | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or not 0 <= self.seed < 2**64
        ):
            raise ValueError(f"Interference.seed must be an int in [0, 2**64), got {self.seed!r}")
        lines = tuple(self.lines)
        if not all(isinstance(line, InterferenceLine) for line in lines):
            raise TypeError(f"Interference.lines must hold InterferenceLine, got {self.lines!r}")
        if self.spikes is not None and not isinstance(self.spikes, Spikes):
            raise TypeError(f"Interference.spikes must be Spikes, got {self.spikes!r}")
        object.__setattr__(self, "lines", lines)

    def _rng(self, *what: Any) -> Any:
        return np.random.default_rng(_native.derive_seed(self.seed, "interference", list(what)))


def _on_coils(name: str, given: tuple[complex, ...] | None, n: int, on: Any) -> Any:
    """``(coil, 1)`` complex128."""
    import torch

    if given is not None and len(given) != n:
        raise ValueError(f"{name}.coils needs {n} factors, one a coil, got {len(given)}")
    return torch.tensor(given or (1.0,) * n, dtype=torch.complex128, device=on)[:, None]


def picked_up(
    spec: Interference, clock: Any, noise_rms: float, n_coils: int, on: Any
) -> tuple[Any, dict]:
    """``((coil, sample) complex64, record)`` of what ``spec`` adds to the samples of ``clock`` on the device ``on``."""
    import torch

    def up(v: Any) -> Any:
        return torch.from_numpy(np.ascontiguousarray(v)).to(on)

    t, turns = up(clock.t_s), up(clock.turns)
    half_band = up(clock.of_sample(0.5 / clock.dwell_s))
    total = torch.zeros((n_coils, len(t)), dtype=torch.complex128, device=on)
    for i, line in enumerate(spec.lines):
        rng = spec._rng("line", str(i))
        shots = int(clock.excitation.max()) + 1 if line.phase == "shot" else 1
        start = rng.uniform(0.0, 1.0, shots)
        start = (
            start[clock.excitation]
            if line.phase == "shot"
            else np.repeat(start, len(clock.samples))
        )
        at = (
            turns
            + up(clock.of_sample(start))
            - t * (line.frequency_hz + 0.5 * line.drift_hz_per_s * t)
        )
        # The receiver's filter lets nothing through that would fold into the band.
        inside = (line.frequency_hz + line.drift_hz_per_s * t).abs() <= half_band
        if not bool(inside.any()):
            raise ValueError(
                f"interference: a line at {line.frequency_hz:g} Hz is outside the receive band of "
                f"+-{float(half_band.max()):g} Hz"
            )
        tone = torch.polar(
            line.strength * noise_rms * inside.double(), 2.0 * math.pi * (at - at.round())
        )
        total += _on_coils("InterferenceLine", line.coils, n_coils, on) * tone
    record: dict[str, Any] = {"interference": spec, "interference_rms": noise_rms}
    if (spikes := spec.spikes) is not None:
        rng = spec._rng("spikes")
        chance = clock.of_sample(spikes.per_second * clock.dwell_s)
        hits = np.flatnonzero(rng.uniform(size=len(chance)) < -np.expm1(-chance))
        size = spikes.strength * noise_rms * np.exp(2j * np.pi * rng.uniform(size=len(hits)))
        coils = _on_coils("Spikes", spikes.coils, n_coils, on)
        total[:, up(hits)] += coils * up(size)
        record["spikes"] = hits.tolist()
    return total.to(torch.complex64), record
