"""Treatments of a simulated tumour course: what each does to the cell density.

Every one is a row of :data:`TREATMENTS`. The values are those of the sources where one is named
and assumptions otherwise (``assumption`` in :func:`record`).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

__all__ = ["TREATMENTS", "Chemotherapy", "Radiotherapy", "Surgery", "record", "resolve"]


@dataclass(frozen=True)
class Radiotherapy:
    r"""Fractions of ``dose_gy`` on ``per_week`` days a week. Each leaves
    :math:`\exp(-\alpha d - \beta d^2)` of the cells (linear-quadratic, a log-kill per fraction).

    60 Gy in 30 fractions: Stupp et al. 2005 (doi:10.1056/NEJMoa043330). ``alpha_beta_gy`` 10:
    Rockne et al. 2009 (doi:10.1007/s00285-008-0219-6). ``alpha_per_gy`` is an assumption, and so is
    ``clearance_days``, the time constant with which dead cells leave; 0 takes them away at once.
    """

    start_day: float = 0.0
    fractions: int = 30
    dose_gy: float = 2.0
    per_week: int = 5
    alpha_per_gy: float = 0.03
    alpha_beta_gy: float = 10.0
    clearance_days: float = 60.0

    def __post_init__(self) -> None:
        positive = (self.dose_gy, self.alpha_per_gy, self.alpha_beta_gy)
        if self.fractions < 1 or not 1 <= self.per_week <= 7 or not self.start_day >= 0:
            raise ValueError(f"radiotherapy: invalid schedule {self}")
        if not all(math.isfinite(v) and v > 0 for v in positive):
            raise ValueError(f"radiotherapy: dose, alpha and alpha/beta must be positive: {self}")
        if not (math.isfinite(self.clearance_days) and self.clearance_days >= 0):
            raise ValueError(
                f"radiotherapy: clearance_days must be finite and not negative: {self}"
            )

    @property
    def survival(self) -> float:
        """Surviving share of one fraction."""
        d = self.dose_gy
        return math.exp(-self.alpha_per_gy * d * (1 + d / self.alpha_beta_gy))

    def days(self) -> list[float]:
        return [
            self.start_day + 7 * (i // self.per_week) + i % self.per_week
            for i in range(self.fractions)
        ]


@dataclass(frozen=True)
class Chemotherapy:
    """``cycles`` of ``on_days`` in every ``cycle_days``, killing ``kill_per_day`` while on.

    The 5 of 28 days: Stupp et al. 2005. ``kill_per_day`` is an assumption.
    """

    start_day: float = 0.0
    kill_per_day: float = 0.02
    cycles: int = 6
    on_days: float = 5.0
    cycle_days: float = 28.0

    def __post_init__(self) -> None:
        if self.cycles < 1 or not self.start_day >= 0 or not 0 < self.on_days <= self.cycle_days:
            raise ValueError(f"chemotherapy: invalid schedule {self}")
        if not (math.isfinite(self.kill_per_day) and self.kill_per_day > 0):
            raise ValueError(f"chemotherapy: kill_per_day must be positive: {self}")

    def rates(self) -> list[tuple[float, float, float]]:
        starts = (self.start_day + i * self.cycle_days for i in range(self.cycles))
        return [(s, s + self.on_days, self.kill_per_day) for s in starts]


@dataclass(frozen=True)
class Surgery:
    """On ``day`` the tissue with density at or above the contrast-enhancing edge, widened by
    ``margin_mm``, becomes a fluid cavity. A tumour that is less dense everywhere has no such tissue: nothing is
    removed then, which ``course`` warns of and records."""

    day: float = 0.0
    margin_mm: float = 0.0

    def __post_init__(self) -> None:
        if not (self.day >= 0 and self.margin_mm >= 0):
            raise ValueError(f"surgery: day and margin_mm must not be negative: {self}")


TREATMENTS: dict[str, type] = {
    "radiotherapy": Radiotherapy,
    "chemotherapy": Chemotherapy,
    "surgery": Surgery,
}


def _name(item: Any) -> str:
    return next(n for n, c in TREATMENTS.items() if type(item) is c)


def resolve(treatment: Any) -> tuple[Any, ...]:
    """``None``, a name (its defaults), one treatment, or a sequence of names and treatments."""
    if treatment is None:
        return ()
    items = treatment if isinstance(treatment, (list, tuple)) else (treatment,)
    out = []
    for item in items:
        if isinstance(item, str) and item in TREATMENTS:
            out.append(TREATMENTS[item]())
        elif type(item) in TREATMENTS.values():
            out.append(item)
        else:
            raise ValueError(f"unknown treatment {item!r}; known {sorted(TREATMENTS)}")
    return tuple(out)


def record(items: tuple[Any, ...]) -> list[dict]:
    return [{"name": _name(i), **asdict(i), "values": "assumption"} for i in items]
