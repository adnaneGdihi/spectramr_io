"""What a functional series holds besides the activation: scanner drift, breathing and the
heartbeat (signal and field), and head motion between volumes. Each is off unless its size is set.
Thermal noise is ``noise_seed``, distortion and dropout are the scanner's ``b0_hz`` and
``b0_spread_hz``, ghosts its ``errors``. Sizes and shapes are ASSUMPTIONS. SIMULATED data."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io.patient_motion import contraction, draw_physiology

__all__ = ["HeadMotion", "Nuisance", "draw_nuisance", "draw_poses"]


@dataclass(frozen=True)
class HeadMotion:
    """In-plane rigid motion between volumes: a random walk of ``walk_mm`` and ``walk_deg`` per
    volume, and with probability ``jerk_rate`` a lasting jerk of ``jerk_mm`` and ``jerk_deg``
    (standard deviations). Poses are rounded to ``step_mm`` and ``step_deg``, so that equal ones
    are simulated once; 0 keeps every pose."""

    walk_mm: float = 0.05
    walk_deg: float = 0.05
    jerk_rate: float = 0.02
    jerk_mm: float = 1.0
    jerk_deg: float = 1.0
    step_mm: float = 0.1
    step_deg: float = 0.1

    def __post_init__(self) -> None:
        values = [getattr(self, f.name) for f in fields(self)]
        if not all(math.isfinite(v) and v >= 0 for v in values) or self.jerk_rate > 1:
            raise ValueError(f"HeadMotion: values must be finite, >= 0 and jerk_rate <= 1: {self}")


@dataclass(frozen=True)
class Nuisance:
    """``drift_percent`` is the change of receiver gain over the run (linear plus a curved part),
    ``drift_hz`` that of the centre frequency. ``respiration_*`` and ``cardiac_*`` are the peak to
    peak change of R2* in grey matter (1/s) and of the uniform field (Hz) over a breath or a beat.
    ``motion`` is a :class:`HeadMotion`."""

    drift_percent: float = 0.0
    drift_hz: float = 0.0
    respiration_r2_per_s: float = 0.0
    respiration_b0_hz: float = 0.0
    cardiac_r2_per_s: float = 0.0
    cardiac_b0_hz: float = 0.0
    motion: HeadMotion | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name not in ("motion", "seed") and not (math.isfinite(v) and v >= 0):
                raise ValueError(f"Nuisance: {f.name} must be finite and at least 0, got {v}")
        if self.motion is not None and not isinstance(self.motion, HeadMotion):
            raise TypeError(f"Nuisance: motion must be a HeadMotion, got {self.motion!r}")

    @classmethod
    def typical(cls, seed: int = 0) -> Nuisance:
        """Every nuisance on, at ASSUMED sizes for 3 T."""
        return cls(1.0, 3.0, 0.15, 1.0, 0.1, 0.2, HeadMotion(), seed)


def draw_nuisance(n: Nuisance, times_s: Any, duration_s: float) -> dict[str, np.ndarray]:
    """At the readout times ``times_s``: ``gain``, ``b0_hz`` (uniform shift) and ``r2_per_s``
    (change of grey-matter R2*)."""
    import torch

    times = np.asarray(times_s, dtype=np.float64)
    g = torch.Generator().manual_seed(int(n.seed))
    u = torch.rand(4, generator=g, dtype=torch.float64).tolist()
    x = times / duration_s
    curve = (2 * u[0] - 1) * x + (2 * u[1] - 1) * x * (x - 1)
    gain = 1.0 + 0.01 * n.drift_percent * curve
    b0 = n.drift_hz * (1.0 if u[2] < 0.5 else -1.0) * x
    r2 = np.zeros_like(times)
    body = draw_physiology(n.seed)
    if n.respiration_r2_per_s or n.respiration_b0_hz:
        b = body.breathing
        flat = _native.patient_breathing(times.reshape(-1).tolist(), b.period_s, b.start)
        breath = np.asarray(flat).reshape(times.shape) - 0.5
        b0 = b0 + n.respiration_b0_hz * breath
        r2 = r2 + n.respiration_r2_per_s * breath
    if n.cardiac_r2_per_s or n.cardiac_b0_hz:
        h = body.heartbeat
        beat = contraction(times / (h.rr_ms * 1e-3) + h.start) - 0.5
        b0 = b0 + n.cardiac_b0_hz * beat
        r2 = r2 + n.cardiac_r2_per_s * beat
    return {"gain": gain, "b0_hz": b0, "r2_per_s": r2}


def draw_poses(motion: HeadMotion | None, volumes: int, seed: int) -> np.ndarray:
    """``(volumes, 3)``: the translation along x and y (mm) and the rotation about z (degrees) of
    each volume. The first volume is at rest, which is the pose of the true maps."""
    import torch

    out = np.zeros((volumes, 3))
    if motion is None:
        return out
    # Derived: the nuisances of the run with seed + 1 are drawn from that number itself.
    g = torch.Generator().manual_seed(_native.derive_seed(int(seed), "head_motion", []))
    walk = torch.randn((volumes, 3), generator=g, dtype=torch.float64).numpy()
    jerk = torch.randn((volumes, 3), generator=g, dtype=torch.float64).numpy()
    now = torch.rand(volumes, generator=g, dtype=torch.float64).numpy() < motion.jerk_rate
    step = walk * [motion.walk_mm, motion.walk_mm, motion.walk_deg]
    step += now[:, None] * jerk * [motion.jerk_mm, motion.jerk_mm, motion.jerk_deg]
    step[0] = 0.0
    out = step.cumsum(0)
    for column, size in enumerate((motion.step_mm, motion.step_mm, motion.step_deg)):
        if size > 0:
            out[:, column] = np.rint(out[:, column] / size) * size
    return out + 0.0  # no negative zeros
