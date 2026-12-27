"""Head motion between the volumes of a functional series, in plane: a random walk, or a head that comes
back to its place, with jerks that last or pass. SIMULATED data."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from spectramr_io import _native

__all__ = ["GROUPS", "KINDS", "HeadMotion", "draw_poses"]

KINDS = ("walk", "returns")
#: Sizes of ``HeadMotion.published``, and what was measured: mean over a run of the RMS displacement from
#: the middle volume (``from_reference_mm``) and from volume to volume (``step_mm``), mean and standard
#: deviation between people. They follow from motion about all six axes. ASSUMPTIONS: as many mm as degrees
#: and the same on every axis; for the children, that every jerk passes within 2 s.
GROUPS: dict[str, dict[str, Any]] = {
    # 18 healthy people of 20 to 27 years, 300 volumes, TR 2.01 s. Their jerks are in the means.
    "adults": {
        "sizes": {"spread": 0.105, "return_s": 60.0, "patient_spread": 0.45},
        "measured": {"from_reference_mm": (0.28, 0.14), "step_mm": (0.06, 0.02)},
        "doi": "10.3389/fnhum.2019.00087",
    },
    # 5 and 6 years, 255 volumes, TR 1.7 s; scans of more than 1.5 mm from the reference left out, and of
    # more than 0.55 mm between volumes for ``step_mm``, which is of the translations alone.
    "children": {
        "sizes": {"spread": 0.5, "return_s": 600.0, "patient_spread": 0.6, "brief": 1.1, "brief_rate": 0.05},
        "measured": {
            "from_reference_mm": (0.64, 0.37), "step_mm": (0.20, 0.13), "median_step_mm": 0.03,
            "largest_mm": 3.54,
        },
        "doi": "10.1371/journal.pone.0094019",
    },
}  # fmt: skip


@dataclass(frozen=True)
class HeadMotion:
    """In-plane rigid motion between volumes. With probability ``jerk_rate`` a volume starts a lasting jerk
    of ``jerk_mm`` and ``jerk_deg`` (standard deviations). Beside that, by ``kind``:

    ``"walk"``: a random walk of ``walk_mm`` and ``walk_deg`` per volume, which leads ever further away.

    ``"returns"``: the head wanders about its place with a standard deviation of ``spread_mm`` and
    ``spread_deg`` and forgets where it was within ``return_s``, so that a step between volumes ``tr`` apart is
    ``spread * sqrt(2 - 2 exp(-tr / return_s))``. With probability ``brief_rate`` a volume starts a jerk of
    ``brief_mm`` and ``brief_deg`` that is over after ``brief_s``. ``patient_spread`` is the relative standard
    deviation of all sizes between patients.

    Poses are rounded to ``step_mm`` and ``step_deg``, so that equal ones are simulated once; 0 keeps every
    pose. ``published`` gives measured sizes."""

    walk_mm: float = 0.05
    walk_deg: float = 0.05
    jerk_rate: float = 0.02
    jerk_mm: float = 1.0
    jerk_deg: float = 1.0
    step_mm: float = 0.1
    step_deg: float = 0.1
    kind: str = "walk"
    spread_mm: float = 0.0
    spread_deg: float = 0.0
    return_s: float = 60.0
    brief_rate: float = 0.0
    brief_mm: float = 0.0
    brief_deg: float = 0.0
    brief_s: float = 2.0
    patient_spread: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"HeadMotion: kind must be one of {KINDS}, got {self.kind!r}")
        values = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "kind"}
        if not all(math.isfinite(v) and v >= 0 for v in values.values()) or self.jerk_rate > 1:
            raise ValueError(f"HeadMotion: values must be finite, >= 0 and jerk_rate <= 1: {self}")
        if self.brief_rate > 1 or not self.return_s > 0 or not self.brief_s > 0:
            raise ValueError("HeadMotion: brief_rate <= 1, return_s > 0 and brief_s > 0")
        mine = ("walk_mm", "walk_deg")
        others = ("spread_mm", "spread_deg", "return_s", "patient_spread")
        others += ("brief_rate", "brief_mm", "brief_deg", "brief_s")
        for name in others if self.kind == "walk" else mine:
            if values[name] != type(self).__dataclass_fields__[name].default:
                raise ValueError(f"HeadMotion: {name} has no effect with kind={self.kind!r}")

    @classmethod
    def published(cls, group: str = "adults") -> HeadMotion:
        """A head that returns, as measured in one of :data:`GROUPS`, poses rounded to 0.05."""
        if group not in GROUPS:
            raise ValueError(f"HeadMotion: group must be one of {tuple(GROUPS)}, got {group!r}")
        v = GROUPS[group]["sizes"]
        return cls(
            kind="returns", jerk_rate=0.0, step_mm=0.05, step_deg=0.05,
            spread_mm=v["spread"], spread_deg=v["spread"], return_s=v["return_s"],
            brief_rate=v.get("brief_rate", 0.0), brief_mm=v.get("brief", 0.0),
            brief_deg=v.get("brief", 0.0), patient_spread=v["patient_spread"],
        )  # fmt: skip


def draw_poses(
    motion: HeadMotion | None, volumes: int, seed: int, tr_s: float | None = None
) -> np.ndarray:
    """``(volumes, 3)``: the translation along x and y (mm) and the rotation about z (degrees) of
    each volume. The first volume is at rest, which is the pose of the true maps. A head that returns
    needs the time ``tr_s`` between the volumes."""
    import torch

    out = np.zeros((volumes, 3))
    if motion is None:
        return out
    # Derived: the nuisances of the run with seed + 1 are drawn from that number itself.
    g = torch.Generator().manual_seed(_native.derive_seed(int(seed), "head_motion", []))
    normal = lambda *shape: torch.randn(shape, generator=g, dtype=torch.float64).numpy()  # noqa: E731
    chance = lambda: torch.rand(volumes, generator=g, dtype=torch.float64).numpy()  # noqa: E731
    first, jerk = normal(volumes, 3), normal(volumes, 3)
    now = chance() < motion.jerk_rate
    lasting = now[:, None] * jerk * [motion.jerk_mm, motion.jerk_mm, motion.jerk_deg]
    if motion.kind == "walk":
        step = first * [motion.walk_mm, motion.walk_mm, motion.walk_deg]
        step += lasting
        step[0] = 0.0
        out = step.cumsum(0)
    else:
        if tr_s is None or not (math.isfinite(tr_s) and tr_s > 0):
            raise ValueError(f"draw_poses: a head that returns needs tr_s > 0, got {tr_s}")
        lasting[0] = 0.0
        out = _wander(first, float(tr_s) / motion.return_s)
        out = out * [motion.spread_mm, motion.spread_mm, motion.spread_deg] + lasting.cumsum(0)
        brief = (chance() < motion.brief_rate)[:, None] * normal(volumes, 3)
        # The jerks that started within the last ``held`` volumes.
        total, held = brief.cumsum(0), max(1, round(motion.brief_s / float(tr_s)))
        total[held:] -= total[:-held].copy()
        out += total * [motion.brief_mm, motion.brief_mm, motion.brief_deg]
        sigma = math.sqrt(math.log1p(motion.patient_spread**2))
        out = (out - out[0]) * math.exp(sigma * float(normal(1)[0]) - 0.5 * sigma**2)
    for column, size in enumerate((motion.step_mm, motion.step_mm, motion.step_deg)):
        if size > 0:
            out[:, column] = np.rint(out[:, column] / size) * size
    return out + 0.0  # no negative zeros


def _wander(normal: np.ndarray, rate: float) -> np.ndarray:
    """``(volume, column)`` of variance 1 and correlation ``exp(-rate * lag)`` from white noise."""
    n = np.arange(len(normal))
    lag = n[:, None] - n
    kernel = np.where(lag >= 0, np.exp(-rate * np.maximum(lag, 0)), 0.0)
    kernel[:, 1:] *= math.sqrt(-math.expm1(-2.0 * rate))
    return kernel @ normal
