"""A cine that reads only while the breath is out: a navigator before each beat. SIMULATED.

A navigator echo measures the height of the diaphragm at every R wave; the scanner reads after those waves alone whose measured
breath lies in a window, and waits through the others. :func:`navigated` finds these waves and returns the ``Physiology`` for
``cine.acquire_cine(mode="prospective")`` and for a gated scan of ``patient_motion``. The heart and the breath go on
as they were. The time and the saturation of the navigator itself are left out, and so is any
correction of the place of the slice. Window and error are ASSUMPTIONS.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from spectramr_io import _native
from spectramr_io.heart_rhythm import true_waves
from spectramr_io.patient_motion import Physiology, breathing_state

__all__ = ["Navigator", "navigated"]


@dataclass(frozen=True)
class Navigator:
    """Waves are taken at a breath of at most ``window``, 0 being end-expiration and 1 end-inspiration. ``error`` is the standard
    deviation of the measured breath, drawn from ``seed``."""

    window: float = 0.2
    error: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0 < self.window <= 1:
            raise ValueError(f"Navigator: window must be in (0, 1], got {self.window}")
        if not (math.isfinite(self.error) and self.error >= 0):
            raise ValueError(f"Navigator: error must be finite and not negative, got {self.error}")


def navigated(
    physiology: Physiology, navigator: Navigator, scan_s: float
) -> tuple[Physiology, dict]:
    """``physiology`` whose scanner sees only the R waves of the first ``scan_s`` seconds that the ``navigator`` takes, and a
    record with the ``efficiency``, the share of the waves that are taken. A scan that needs more waves is refused by its
    planner: give a longer ``scan_s``."""
    heart, breathing = physiology.heartbeat, physiology.breathing
    if heart is None or breathing is None:
        raise ValueError("navigated: needs a heart that beats and a patient who breathes")
    if heart.gate_ms is None:
        raise ValueError("navigated: needs a heartbeat with gate_ms, 0 for none")
    if not (math.isfinite(scan_s) and scan_s > 0):
        raise ValueError(f"navigated: scan_s must be positive, got {scan_s}")
    waves = true_waves(heart, scan_s) if heart.triggers_s is None else np.asarray(heart.triggers_s)
    waves = waves[(waves >= 0) & (waves <= scan_s)]
    draws = np.random.default_rng(_native.derive_seed(int(navigator.seed), "navigator", []))
    seen = breathing_state(waves, breathing) + navigator.error * draws.standard_normal(len(waves))
    taken = waves[seen <= navigator.window]
    if not len(taken):
        raise ValueError(
            f"navigated: no R wave of {scan_s:g} s lies in the window {navigator.window:g}; widen it or scan longer"
        )
    record = {
        "window": navigator.window, "error": navigator.error, "seed": int(navigator.seed),
        "waves": len(waves), "taken": len(taken), "efficiency": len(taken) / len(waves),
        "status": "assumption",
    }  # fmt: skip
    return replace(physiology, heartbeat=replace(heart, triggers_s=tuple(taken.tolist()))), record
