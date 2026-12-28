"""What a functional series holds besides the activation: scanner drift, breathing and the
heartbeat (signal and field), and head motion between volumes. Each is off unless its size is set.
Thermal noise is ``noise_seed``, distortion and dropout are the scanner's ``b0_hz`` and
``b0_spread_hz``, ghosts its ``errors``. Shapes are ASSUMPTIONS, and so are sizes but those of
``Nuisance.published``. SIMULATED data."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io.functional_motion import HeadMotion, draw_poses
from spectramr_io.functional_noise import PhysiologicalNoise
from spectramr_io.functional_values import FIELDS_T
from spectramr_io.heart_filling import Filling
from spectramr_io.patient_motion import END_SYSTOLE, FILLED, contraction, draw_physiology
from spectramr_io.patient_susceptibility import GAMMA

__all__ = ["HeadMotion", "Nuisance", "draw_nuisance", "draw_poses"]


#: Frequency drift of a 3 T scanner, Hz per minute: the mean of 0.29 before and 0.43 after a
#: functional scan, on 95 scanners (10.1016/j.neuroimage.2021.118430).
DRIFT_HZ_PER_MIN = 0.36
#: Peak to peak change of the field in the brain over a breath, ppm: 1.45 to 4 Hz at 7 T
#: (10.1002/mrm.10145), 1.3 Hz at 3 T (arXiv 2007.09597).
BREATH_PPM = 0.01
#: The pulse in the vessels of the brain has one wave a beat, without the part of the atrium.
_PULSE = Filling(FILLED - END_SYSTOLE, 0.0)


@dataclass(frozen=True)
class Nuisance:
    """``drift_percent`` is the change of receiver gain over the run (linear plus a curved part),
    ``drift_hz`` that of the centre frequency. ``respiration_*`` and ``cardiac_*`` are the peak to
    peak change of R2* in grey matter (1/s) and of the uniform field (Hz) over a breath or a beat.
    ``motion`` is a :class:`HeadMotion`, ``noise`` a :class:`PhysiologicalNoise`: random fluctuations
    in proportion to the signal, beside the regular breaths and beats of the other terms."""

    drift_percent: float = 0.0
    drift_hz: float = 0.0
    respiration_r2_per_s: float = 0.0
    respiration_b0_hz: float = 0.0
    cardiac_r2_per_s: float = 0.0
    cardiac_b0_hz: float = 0.0
    motion: HeadMotion | None = None
    seed: int = 0
    noise: PhysiologicalNoise | None = None

    def __post_init__(self) -> None:
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name not in ("motion", "seed", "noise") and not (math.isfinite(v) and v >= 0):
                raise ValueError(f"Nuisance: {f.name} must be finite and at least 0, got {v}")
        if self.motion is not None and not isinstance(self.motion, HeadMotion):
            raise TypeError(f"Nuisance: motion must be a HeadMotion, got {self.motion!r}")
        if self.noise is not None and not isinstance(self.noise, PhysiologicalNoise):
            raise TypeError(f"Nuisance: noise must be a PhysiologicalNoise, got {self.noise!r}")

    @classmethod
    def typical(cls, seed: int = 0) -> Nuisance:
        """Every nuisance on, at ASSUMED sizes for 3 T."""
        return cls(1.0, 3.0, 0.15, 1.0, 0.1, 0.2, HeadMotion(), seed)

    @classmethod
    def published(cls, field_t: float, run_s: float, seed: int = 0) -> Nuisance:
        """The sizes that were measured, for a run of ``run_s`` at ``field_t``: physiological noise of
        ``functional_values``; a frequency drift of :data:`DRIFT_HZ_PER_MIN` at 3 T and a field change
        over a breath of :data:`BREATH_PPM`, both in proportion to the field. The walk of
        :class:`HeadMotion` gives a mean framewise displacement of 0.11 mm, as in young adults who lie
        still (0.114 mm, 10.2463/mrms.mp.2020-0081).
        ASSUMPTIONS: the gain drift of 1 % and the jerks. The R2* and field of the heartbeat have
        no separate size: the noise holds the cardiac part."""
        if not FIELDS_T[0] <= field_t <= FIELDS_T[1] or not run_s > 0:
            raise ValueError(
                f"Nuisance.published: measured from {FIELDS_T[0]} to {FIELDS_T[1]} T and for a "
                f"positive run_s, got {field_t} T and {run_s} s"
            )
        return cls(
            drift_percent=1.0,
            drift_hz=DRIFT_HZ_PER_MIN * field_t / 3.0 * run_s / 60.0,
            respiration_b0_hz=BREATH_PPM * 1e-6 * GAMMA * field_t,
            motion=HeadMotion(),
            seed=seed,
            noise=PhysiologicalNoise(),
        )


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
        beat = contraction(times / (h.rr_ms * 1e-3) + h.start, _PULSE) - 0.5
        b0 = b0 + n.cardiac_b0_hz * beat
        r2 = r2 + n.cardiac_r2_per_s * beat
    return {"gain": gain, "b0_hz": b0, "r2_per_s": r2}
