"""Errors that a readout sees as a shift of its k-space position and a phase common to all cells:
eddy currents from one gradient axis on another, their uniform field, and a drift of the static
field. SIMULATED.

With ``L_j(t; tau) = int dG_j/dt' exp(-(t - t') / tau) dt'`` the lag of gradient axis ``j``,

* ``eddy_cross`` ``(from, to, amplitude, tau_ms)`` takes ``a L_from`` off the gradient ``to``, in the
  convention of ``ScannerErrors.eddy``;
* ``eddy_b0`` ``(axis, mm, tau_ms)`` adds the uniform frequency ``c L_axis``: the lag acts as if the
  isocentre of that axis lay ``c`` millimetres away;
* ``field_drift`` (:class:`FieldDrift`) adds a uniform frequency that depends on the time in the scan.

Served by ``scan_volume``, whose readouts hold one coherence each: both are then integrals since the
excitation. In ``play`` every coherence has its own history, which its engine does not follow for
these terms, so the other scans refuse them by name.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io._kept import Kept, frozen
from spectramr_io.sequence_read import read_roles

__all__ = ["FieldDrift", "line_terms"]

_AXES = "xyz"
#: Amplitude of the unit run of the engine; its answer is linear in it.
_UNIT = 0.5
_MOMENTS = Kept(8)


@dataclass(frozen=True)
class FieldDrift:
    """Off-resonance in Hz at ``t`` seconds after the first pulse: ``hz_per_s t`` and, for each
    ``(hz, tau_s)`` of ``settling``, ``hz (1 - exp(-t / tau))``: a magnet or its iron that warms up."""

    hz_per_s: float = 0.0
    settling: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        rate, terms = (
            float(self.hz_per_s),
            tuple((float(a), float(tau)) for a, tau in self.settling),
        )
        if not math.isfinite(rate) or not all(
            math.isfinite(a) and math.isfinite(tau) and tau > 0 for a, tau in terms
        ):
            raise ValueError(
                f"FieldDrift: needs a finite hz_per_s and (hz, tau_s > 0) terms, got {self}"
            )
        object.__setattr__(self, "hz_per_s", rate)
        object.__setattr__(self, "settling", terms)

    def at(self, t_s: Any) -> Any:
        """Hz at the times ``t_s``."""
        t = np.asarray(t_s, dtype=np.float64)
        out = self.hz_per_s * t
        for hz, tau in self.settling:
            out = out - hz * np.expm1(-t / tau)
        return out

    def still(self) -> bool:
        """True for a drift that changes nothing."""
        return self.hz_per_s == 0.0 and not any(a for a, _ in self.settling)


def checked_terms(errors: Any) -> dict[str, tuple]:
    """``eddy_cross`` and ``eddy_b0`` of ``errors`` as plain tuples."""
    cross, b0 = [], []
    for source, to, a, tau in errors.eddy_cross:
        if source not in tuple(_AXES) or to not in tuple(_AXES) or source == to:
            raise ValueError(
                f"eddy_cross holds (from, to, amplitude, tau_ms) of two different axes, got {source!r} on {to!r}"
            )
        cross.append((source, to, float(a), float(tau)))
    for axis, mm, tau in errors.eddy_b0:
        if axis not in tuple(_AXES):
            raise ValueError(f"eddy_b0 holds (axis, mm, tau_ms), got the axis {axis!r}")
        b0.append((axis, float(mm), float(tau)))
    if not all(abs(a) < 1 and 0 < tau < math.inf for *_, a, tau in cross):
        raise ValueError(f"eddy_cross needs |amplitude| < 1 and tau_ms > 0, got {cross}")
    if not all(math.isfinite(c) and 0 < tau < math.inf for _, c, tau in b0):
        raise ValueError(f"eddy_b0 needs finite mm and tau_ms > 0, got {b0}")
    drift = errors.field_drift
    if drift is not None and not isinstance(drift, FieldDrift):
        raise TypeError(f"field_drift must be a FieldDrift, got {type(drift).__name__}")
    return {"eddy_cross": tuple(cross), "eddy_b0": tuple(b0)}


def active_terms(errors: Any) -> list[str]:
    """The names of the terms of this module that change a scan."""
    out = [n for n in ("eddy_cross", "eddy_b0") if any(row[-2] for row in getattr(errors, n))]
    if errors.field_drift is not None and not errors.field_drift.still():
        out.append("field_drift")
    return out


def _lag_moments(seq: Any, scanner: Any, delay: Sequence[float], tau_s: float) -> Any:
    """``int L_j(t) dt`` from the excitation to every sample, ``(readout, sample, 3)`` cycles/m."""

    def moments(eddy: list) -> Any:
        given = (float(scanner.field_t), list(delay), eddy, False)
        return _MOMENTS.of(
            seq.native, frozen(given), lambda: _native.sequence_lines(seq.native, *given)["q"]
        )

    return (moments([]) - moments([(_UNIT, tau_s)])) / _UNIT


def line_terms(seq: Any, a: dict, errors: Any, scanner: Any) -> tuple[Any, Any]:
    """``(shift (line, sample, 3) cycles/m or None, turns (line, sample) or None)`` that the active
    terms add to the readouts of ``a``; a sample has the phase ``exp(-2 pi i turns)``."""
    lines, names = a["readouts"], active_terms(errors)
    delay = [v * 1e-6 for v in errors.gradient_delay_us]
    moments: dict[float, Any] = {}

    def moment(axis: str, tau_ms: float) -> Any:
        if tau_ms not in moments:
            moments[tau_ms] = _lag_moments(seq, scanner, delay, tau_ms * 1e-3)[lines]
        return moments[tau_ms][..., _AXES.index(axis)]

    shift = turns = None
    if "eddy_cross" in names:
        shift = np.zeros((len(lines), len(a["t"]), 3))
        for source, to, size, tau in errors.eddy_cross:
            shift[..., _AXES.index(to)] -= size * moment(source, tau)
    if "eddy_b0" in names or "field_drift" in names:
        turns = np.zeros((len(lines), len(a["t"])))
    if "eddy_b0" in names:
        for axis, mm, tau in errors.eddy_b0:
            turns += mm * 1e-3 * moment(axis, tau)
    if "field_drift" in names:
        times, _ = _native.sequence_lags(seq.native, [0.0] * 3, [1.0])
        excites = [i for i, (excites, _) in enumerate(read_roles(seq)) if excites]
        start = np.asarray(times)[excites][a["excitations"]]
        turns += errors.field_drift.at(start)[:, None] * np.asarray(a["dephasing"])[None]
    return shift, turns
