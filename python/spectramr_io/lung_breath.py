"""Lungs whose density follows the breath: the same tissue in more air as they fill. SIMULATED.

``PatientSpec("heart", ..., lungs=LungBreath())``, or one of a ``"thorax"``, keeps the mass of the lungs over a breath, so their proton density falls by
``rest_ml / (rest_ml + breath * tidal_ml)`` while the diaphragm moves as before. Ventilation signals are not modelled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

__all__ = ["LungBreath"]

#: T2* of both ends of a quiet breath did not differ in five volunteers at 1.5 and 3 T.
T2_STAR = "10.1002/mrm.22829"
#: The anatomies whose slices hold lungs that breathe.
BREATHING = ("heart", "thorax")


@dataclass(frozen=True)
class LungBreath:
    """``rest_ml`` is the air and tissue of both lungs at end-expiration and ``tidal_ml`` what a full breath adds; both defaults
    are ASSUMPTIONS. ``t2_star`` is ``"held"``: over a quiet breath T2* did not change (:data:`T2_STAR`). A deep breath, above ``rest_ml``, is
    refused, because the drawn diaphragm moves as in quiet breathing."""

    rest_ml: float = 2800.0
    tidal_ml: float = 500.0
    t2_star: str = "held"

    def __post_init__(self) -> None:
        for name in ("rest_ml", "tidal_ml"):
            v = getattr(self, name)
            if isinstance(v, bool) or not (math.isfinite(v) and v >= 0):
                raise ValueError(f"LungBreath: {name} must be finite and not negative, got {v!r}")
        if not self.rest_ml > 0:
            raise ValueError("LungBreath: rest_ml must be positive")
        if self.tidal_ml > self.rest_ml:
            raise ValueError(
                f"LungBreath: a breath of {self.tidal_ml:g} ml into {self.rest_ml:g} ml is deeper than the drawn motion"
            )
        if self.t2_star != "held":
            raise ValueError(
                f"LungBreath: t2_star is 'held', got {self.t2_star!r}; no T2* of a deep breath was read. Set one with "
                "dataclasses.replace(maps, r2_prime=...)"
            )

    def volume_ml(self, breath: float) -> float:
        return self.rest_ml + breath * self.tidal_ml

    def density(self, breath: float) -> float:
        """The proton density at ``breath`` over that at end-expiration."""
        return self.rest_ml / self.volume_ml(breath)

    def record(self, breath: float) -> dict[str, Any]:
        return {
            "volume_ml": self.volume_ml(breath), "density_scale": self.density(breath), "t2_star": f"held: {T2_STAR}",
            "volumes": "assumption",
        }  # fmt: skip


def check_lungs(lungs: Any, anatomy: str) -> None:
    if not isinstance(lungs, LungBreath):
        raise TypeError(f"patient_twin: lungs is a LungBreath, got {lungs!r}")
    if anatomy not in BREATHING:
        raise ValueError(
            f"patient_twin: lungs is a heart option and one of {BREATHING[1]!r} (their slices hold lungs that breathe); anatomy is {anatomy!r}"
        )
