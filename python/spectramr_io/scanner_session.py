"""One scanner through a session: its field and its gradients drift from scan to scan. SIMULATED.

``FieldDrift`` is the drift within a scan. Between scans the field of a permanent magnet moves with the temperature of
the room, by hundreds of ppm in a day at 49 mT, and so may the gain of the gradients.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io.nuclei import GAMMA_HZ_PER_T
from spectramr_io.scanner_errors import ScannerErrors

__all__ = ["SessionDrift", "session"]


@dataclass(frozen=True)
class SessionDrift:
    """``ppm_per_hour`` is the steady drift of the field and ``ppm_walk`` the standard deviation of a random walk after an hour,
    as ``gain_per_hour`` and ``gain_walk`` are of the gradients, each for x, y and z and relative. ``seed`` draws the walks. All
    values are inputs."""

    ppm_per_hour: float = 0.0
    ppm_walk: float = 0.0
    gain_per_hour: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gain_walk: tuple[float, float, float] = (0.0, 0.0, 0.0)
    seed: int | None = None

    def __post_init__(self) -> None:
        for name in ("gain_per_hour", "gain_walk"):
            row = tuple(float(v) for v in getattr(self, name))
            if len(row) != 3:
                raise ValueError(f"SessionDrift.{name} needs three numbers, got {row}")
            object.__setattr__(self, name, row)
        walks = (self.ppm_walk, *self.gain_walk)
        if not all(map(math.isfinite, (self.ppm_per_hour, *self.gain_per_hour, *walks))):
            raise ValueError(f"SessionDrift holds a value that is not finite: {self}")
        if min(walks) < 0:
            raise ValueError("SessionDrift: a walk is a standard deviation and not negative")
        if any(walks) and self.seed is None:
            raise ValueError("SessionDrift: a random walk needs a seed")


def session(
    scanner: Any, times_h: Sequence[float], drift: SessionDrift
) -> tuple[list[Any], dict[str, Any]]:
    """``(scanners, record)``: ``scanner`` as it is at each of ``times_h``, hours after it was set up, in rising order. The
    change of the field is added to ``b0_hz`` and that of the gradients to ``ScannerErrors.gradient_scale_error``. A scanner that
    sets its frequency before each scan is ``prescan(..., Prescan(shim_order=0))`` of these."""
    t = np.asarray(times_h, dtype=np.float64)
    if t.ndim != 1 or not t.size or not np.isfinite(t).all() or t[0] < 0 or (np.diff(t) < 0).any():
        raise ValueError(f"session: times_h must rise from 0 or later, got {times_h!r}")
    walk = np.array([drift.ppm_walk, *drift.gain_walk])
    steps = np.zeros((t.size, 4))
    if drift.seed is not None:
        rng = np.random.default_rng(_native.derive_seed(int(drift.seed), "scanner_session", []))
        steps = rng.standard_normal(steps.shape) * np.sqrt(np.diff(t, prepend=0.0))[:, None]
    rate = np.array([drift.ppm_per_hour, *drift.gain_per_hour])
    rows = t[:, None] * rate + np.cumsum(steps, 0) * walk
    errors = ScannerErrors() if scanner.errors is None else scanner.errors
    larmor_mhz = GAMMA_HZ_PER_T * float(scanner.field_t) * 1e-6
    out = []
    for ppm, *gain in rows.tolist():
        now = scanner
        if ppm:
            now = replace(now, b0_hz=now.b0_hz + ppm * larmor_mhz)
        if any(gain):
            total = tuple((1.0 + e) * (1.0 + g) - 1.0 for e, g in
                          zip(errors.gradient_scale_error, gain, strict=True))  # fmt: skip
            now = replace(now, errors=replace(errors, gradient_scale_error=total))
        out.append(now)
    record = {
        "simulated": "SIMULATED", "times_h": t.tolist(), "field_ppm": rows[:, 0].tolist(),
        "gradient_gain": rows[:, 1:].tolist(),
    }  # fmt: skip
    return out, record
