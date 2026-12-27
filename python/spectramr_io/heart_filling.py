"""How a ventricle fills between two beats: early by itself, then, just before the next R wave, by the
contraction of the atrium. SIMULATED."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["ADULT", "ASSUMED", "EJECTION", "Filling", "volume"]

#: Radius of the cavity at end-systole over end-diastole, and how much one over its length grows, as
#: ``patient/heart.rs`` draws them.
EJECTION, _SHORTENING = 0.64, 0.136
#: Peak rates of filling of 120 healthy adults, early and by the atrium, in end-diastolic volumes per second, for the
#: middle of the six decades from 20 to 79 years (Maceira 2006, doi:10.1080/10976640600572889, tables 5 to 7,
#: balanced cines at 21.6 ms). Their spread within a decade is 0.8 and 0.5.
_AGES = (25.0, 35.0, 45.0, 55.0, 65.0, 75.0)
_RATES = {
    "all": ((4.8, 4.3, 3.8, 3.4, 2.9, 2.3), (1.5, 1.9, 2.3, 2.7, 3.1, 3.5)),
    "male": ((4.7, 4.2, 3.7, 3.2, 2.7, 2.2), (1.6, 2.0, 2.4, 2.8, 3.2, 3.6)),
    "female": ((5.0, 4.5, 4.0, 3.5, 3.0, 2.5), (1.3, 1.7, 2.1, 2.5, 3.0, 3.4)),
}
#: The RR interval, s, at which the paper's rates are taken to hold, as it states none, and the share of it that the
#: contraction of the atrium lasts: ASSUMPTIONS.
_RR_S, _ATRIAL = 0.925, 0.14
#: The same for a record of a scan.
ASSUMED = {"rr_ms_of_the_rates": _RR_S * 1e3, "atrial": _ATRIAL}


def volume(contraction: Any) -> Any:
    """The volume of a healthy ventricle at a contraction over that at end-diastole."""
    c = np.asarray(contraction, dtype=np.float64)
    return (1 + (EJECTION - 1) * c) ** 2 / (1 + _SHORTENING * c)


def _peak(high: float, low: float) -> float:
    """The peak rate at which the volume grows while the contraction falls by a cosine from ``high`` to ``low``, times
    how long that takes."""
    way = np.linspace(0, 1, 401)
    level = low + (high - low) * 0.5 * (1 + np.cos(math.pi * way))
    return float(np.gradient(volume(level), way).max())


@dataclass(frozen=True)
class Filling:
    """``early`` is how long the early filling lasts and ``atrial`` the contraction of the atrium, shares of
    the regular RR interval; ``left`` is the contraction at which the early filling ends, the atrium's part, 0
    for a heart whose atrium does nothing. The defaults are :meth:`published` for all ages."""

    early: float = 0.210
    left: float = 0.259
    atrial: float = _ATRIAL

    def __post_init__(self) -> None:
        if not (self.early > 0 and self.atrial > 0 and 0 <= self.left < 1):
            raise ValueError(f"filling needs early and atrial > 0 and left in [0, 1), got {self}")
        if self.early + self.atrial > 0.65:
            raise ValueError(f"filling: both parts must fit into the 0.65 of a diastole: {self}")

    @classmethod
    def of_rates(cls, early_per_s: float, atrial_per_s: float) -> Filling:
        """The filling with these peak rates, in end-diastolic volumes per second at 65 beats a minute."""
        want = atrial_per_s * _ATRIAL * _RR_S
        low, high = 0.0, 0.999
        if not 0 <= want < _peak(high, 0.0):
            raise ValueError(f"filling: the atrium cannot fill at {atrial_per_s} volumes a second")
        for _ in range(50):
            middle = 0.5 * (low + high)
            low, high = (middle, high) if _peak(middle, 0.0) < want else (low, middle)
        left = round(0.5 * (low + high), 6)
        return cls(_peak(1.0, left) / early_per_s / _RR_S, left)

    @classmethod
    def published(cls, age: float | None = None, sex: str = "all") -> Filling:
        """The mean of healthy adults of ``age`` years, 25 to 75, or of all, and of ``sex`` ``male``, ``female`` or
        ``all``."""
        if sex not in _RATES:
            raise ValueError(f"filling: sex {sex!r} is not one of {sorted(_RATES)}")
        if age is not None and not _AGES[0] <= age <= _AGES[-1]:
            raise ValueError(f"filling: published for ages of 25 to 75 years, got {age}")
        rates = (np.mean(r) if age is None else np.interp(age, _AGES, r) for r in _RATES[sex])
        return cls.of_rates(*(float(v) for v in rates))

    @property
    def atrial_share(self) -> float:
        """The part of the area ejected by a regular beat that the atrium fills."""
        area = lambda c: (1 + (EJECTION - 1) * c) ** 2  # noqa: E731
        return (1 - area(self.left)) / (1 - area(1.0))

    def contraction(self, since: Any, diastole: Any, peak: Any, atrium: Any = True) -> Any:
        """The contraction ``since`` end-systole, in regular RR intervals, of a ventricle that contracted to
        ``peak`` and has ``diastole`` until the next R wave. Where ``atrium`` is false it does not contract."""
        level = np.minimum(self.left, peak)
        fall = level + (peak - level) * (
            0.5 * (1 + np.cos(np.minimum(math.pi * since / self.early, math.pi)))
        )
        begin = np.maximum(diastole - self.atrial, 0.0)
        way = np.clip((since - begin) / np.maximum(diastole - begin, 1e-9), 0.0, 1.0)
        # In a shorter diastole the valve is open for a part of the contraction alone.
        kick = np.where(atrium, level, 0.0) * np.minimum(diastole / self.atrial, 1.0)
        return fall - kick * (0.5 * (1 - np.cos(math.pi * way)))


#: The filling of a :class:`Heartbeat` that says nothing: healthy adults of all ages.
ADULT = Filling()
