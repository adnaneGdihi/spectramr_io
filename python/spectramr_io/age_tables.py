"""Numbers by age and sex behind ``demographics.Demographics``: the head and the tissue of a child, the size of a ventricle and of a
prostate. SIMULATED patients; what is an ASSUMPTION says so here.
"""

from __future__ import annotations

import math

__all__ = [
    "GROWN",
    "HEAD_CM",
    "HEART_AGES",
    "NEWBORN",
    "PROSTATE_AGES",
    "child_head",
    "child_tissue",
    "heart_scales",
    "late_tissue",
    "maturity",
    "prostate_ml",
    "prostate_scale",
]  # fmt: skip

#: The age at which a head has its adult size here, years.
GROWN = 18.0
_YEARS = (0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, GROWN)
#: Median head circumference in cm: the WHO child growth standards to 5 years; the last, of an adult, is an ASSUMPTION
#: joined by a line.
HEAD_CM = {
    "male": (34.46, 40.51, 43.33, 46.07, 48.25, 49.46, 50.21, 50.74, 56.0),
    "female": (33.88, 39.53, 42.20, 44.90, 47.18, 48.51, 49.33, 49.92, 54.8),
}
#: Scalp and skull at birth and in an adult, cm, with a line between. ASSUMPTIONS; the adult one is that of the drawn head.
_SHELL_CM = (0.45, 1.1)

SEVEN_TESLA, RATIO = "10.1002/mrm.30403", "10.1148/radiol.2352031769"
_GREY_T2 = 119.0 / 37.0 * 79.6 / 1.8 / 110.0
#: T1 and T2 at term over those of an adult. T1, and T2 of white matter: 40 weeks over adult, both at 7 T (:data:`SEVEN_TESLA`; the adults are
#: those of ``tissue_table(7.0)``). T2 of grey matter: the white matter relaxes 1.8 times slower than it at 3 T (:data:`RATIO`).
NEWBORN = {
    "cortical_grey": (2775.0 / 1939.0, _GREY_T2),
    "deep_grey": (2486.0 / 1939.0, _GREY_T2),
    "white_matter": (2933.0 / 1126.0, 119.0 / 37.0),
    "cerebellar_grey": (2653.0 / 1939.0, _GREY_T2),
    "cerebellar_white": (2653.0 / 1126.0, 99.0 / 37.0),
}
#: ``(share, years)`` of the two exponentials by which a child's tissue nears that of an adult. That there are two, and that most of
#: the way lies in the first year, is published (10.1097/rli.0000000000000435); the numbers are ASSUMPTIONS.
MATURING = ((0.9, 0.35), (0.1, 5.0))
#: The age from which T1 and T2 rise again (10.1097/RLI.0000000000000720).
LATE = 60.0

#: LV end-diastolic volume of men and women in ml, and over body surface by decade (10.1186/s12968-020-00683-3, tables 2 to 4).
HEART_AGES = (20.0, 70.0)
_LV_ML = {"male": (155.0, 79.0), "female": (123.0, 73.0)}
_LV_INDEX = {"male": (86.0, 81.0, 83.0, 77.0, 78.0), "female": (77.0, 77.0, 73.0, 68.0, 68.0)}
#: Mean thickness of its wall in the middle, mm (table 27 of the same).
_LV_WALL = {"male": 7.2, "female": 6.0}
#: The means of the drawn ventricle: its volume in ml, that of an ellipsoid of 24.5 by 46 mm, and its wall in mm.
_DRAWN_LV = (4 / 3 * math.pi * 24.5**2 * 46.0 * 1e-3, 9.25)

#: Volume of a prostate in ml and its growth per year at 18, volume at 89 (10.1111/bju.70169, men without symptoms).
PROSTATE_AGES = (18.0, 89.0)
_PROSTATE = (18.7, 0.10, 41.3)
_DRAWN_PROSTATE_ML = 4 / 3 * math.pi * 26.0 * 18.0 * 24.0 * 1.025**3 * 1e-3


def _along(x: float, xs: tuple[float, ...], ys: tuple[float, ...]) -> float:
    i = max(1, next((k for k, v in enumerate(xs) if v >= x), len(xs) - 1))
    share = min(max((x - xs[i - 1]) / (xs[i] - xs[i - 1]), 0.0), 1.0)
    return ys[i - 1] + share * (ys[i] - ys[i - 1])


def child_head(age: float, sex: str) -> float:
    """The length of the inside of a skull at ``age`` over that of an adult of the same sex, 1 from :data:`GROWN` on."""

    def inner(years: float) -> float:
        shell = _along(years, (0.0, GROWN), _SHELL_CM)
        return _along(years, _YEARS, HEAD_CM[sex]) - 2 * math.pi * shell

    return 1.0 if age >= GROWN else inner(age) / inner(GROWN)


def maturity(age: float) -> float:
    """How much of the difference between a newborn's tissue and an adult's is left at ``age`` years: 1 at term."""
    return 0.0 if age >= GROWN else sum(share * math.exp(-age / t) for share, t in MATURING)


def child_tissue(age: float) -> dict[str, tuple[float, float, float, float]]:
    """Factors on T1, T2, PD and ADC of each tissue of the brain; the last two are held."""
    left = maturity(age)
    return {
        name: (1 + left * (t1 - 1), 1 + left * (t2 - 1), 1.0, 1.0)
        for name, (t1, t2) in NEWBORN.items()
    }


def late_tissue(age: float, per_decade: float) -> dict[str, tuple[float, float, float, float]]:
    """Factors on T1 and T2 that rise by ``per_decade`` in every ten years after :data:`LATE`."""
    more = 1 + per_decade * max(age - LATE, 0.0) / 10
    return dict.fromkeys(NEWBORN, (more, more, 1.0, 1.0))


def heart_scales(age: float, sex: str) -> tuple[float, float]:
    """``(cavity, wall)`` of a ``HeartFunction`` whose drawn ventricle then has, on average, the published volume and wall."""
    ml, index = _LV_ML[sex]
    ml *= _along(age, (25.0, 35.0, 45.0, 55.0, 65.0), _LV_INDEX[sex]) / index
    volume, wall = _DRAWN_LV
    return (ml / volume) ** (1 / 3), _LV_WALL[sex] / wall


def prostate_ml(age: float) -> float:
    """Volume of the gland: the parabola through both volumes with the growth at 18 (``derived``)."""
    first, slope, last = _PROSTATE
    low, high = PROSTATE_AGES
    bend = (last - first - slope * (high - low)) / (high - low) ** 2
    return first + slope * (age - low) + bend * (age - low) ** 2


def prostate_scale(age: float) -> float:
    """The factor on the lengths of the drawn gland."""
    return (prostate_ml(age) / _DRAWN_PROSTATE_ML) ** (1 / 3)
