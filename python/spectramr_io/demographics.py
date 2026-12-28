"""Age and sex of a patient: the size of the head, of the brain in it and of its ventricles, the T1 and T2 of a child, the size of a
heart and of a prostate, and how the heart fills. SIMULATED.

The volumes are regressions of 300 healthy adults of 21 to 85 years at 3 T (10.1002/brb3.3619): the volume inside the skull by
sex, and the brain and the CSF as shares of it by age and sex. The patient of the twin without demographics stands for an adult of
30 years between the sexes. How the shares become sizes is an ASSUMPTION (``docs/patient-twin.md``). The numbers of children and of
the other organs are in ``age_tables``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from spectramr_io import age_tables
from spectramr_io.heart_filling import Filling
from spectramr_io.heart_function import HeartFunction

__all__ = ["AGES", "Demographics", "brain_share", "fluid_share", "options_of"]

SOURCE = "10.1002/brb3.3619"
#: The ages of the regressions, years.
AGES = (21.0, 85.0)
#: Mean volume inside the skull, ml.
INTRACRANIAL_ML = {"male": 1503.0, "female": 1326.0}
#: ``(constant, per year, per year squared)`` of the share of it, percent.
_BRAIN = {"male": (85.0, 0.211, -0.0036), "female": (87.1, 0.192, -0.0033)}
_FLUID = {"male": (15.1, -0.224, 0.0036), "female": (12.9, -0.193, 0.0032)}
#: The age that the drawn patient stands for. Assumption.
_DRAWN_AGE = 30.0
#: The area of a ventricle grows with its width to this power: width times the root of it as length.
_POWER = 1.5


def _share(table: dict[str, tuple[float, float, float]], age: float, sex: str) -> float:
    a, b, c = table[sex]
    return a + b * age + c * age**2


def brain_share(age: float, sex: str) -> float:
    """Percent of the volume inside the skull that is brain."""
    return _share(_BRAIN, age, sex)


def fluid_share(age: float, sex: str) -> float:
    """Percent of it that is cerebrospinal fluid."""
    return _share(_FLUID, age, sex)


@dataclass(frozen=True)
class Demographics:
    """``age`` in years, 0 (born at term) to 85, and ``sex``, ``male`` or ``female``, of a patient. ``PatientSpec(demographics=...)``
    gives a brain its size, and that of a child under 18 its T1 and T2; a heart of 20 to 70 years its cavity and wall; a prostate of 18 to 85
    its volume. :meth:`filling` is that of the heart. ``ageing`` is the share by which T1 and T2 of the brain rise in every ten years
    after 60; no source gives the number, so it is 0 unless set. Everything else that varies between patients is drawn as before."""

    age: float
    sex: str
    ageing: float = 0.0

    def __post_init__(self) -> None:
        if self.sex not in INTRACRANIAL_ML:
            raise ValueError(
                f"Demographics: sex is one of {sorted(INTRACRANIAL_ML)}, got {self.sex!r}"
            )
        high = AGES[1]
        if isinstance(self.age, bool) or not (math.isfinite(self.age) and self.age >= 0):
            raise ValueError(f"Demographics: age is in years, got {self.age!r}")
        if self.age > high:
            raise ValueError(f"Demographics: published up to {high:g} years, got {self.age:g}")
        if isinstance(self.ageing, bool) or not 0 <= self.ageing <= 0.2:
            raise ValueError(f"Demographics: ageing is a share in [0, 0.2], got {self.ageing!r}")

    def sizes(self) -> tuple[float, float, float, float]:
        """Factors on the lengths of the head, on those of the brain inside it, on the width of the ventricles, and on what lies in
        the brain of a child. Below the ages of the regressions the shares are those of the youngest adult (an ASSUMPTION)."""
        age = max(self.age, AGES[0])
        child = age_tables.child_head(self.age, self.sex)
        middle = sum(INTRACRANIAL_ML.values()) / len(INTRACRANIAL_ML)
        # Of the same sex at the drawn age: the head already carries the difference between the sexes.
        brain = brain_share(age, self.sex) / brain_share(_DRAWN_AGE, self.sex)
        fluid = fluid_share(age, self.sex) / fluid_share(_DRAWN_AGE, self.sex)
        return (
            (INTRACRANIAL_ML[self.sex] / middle) ** (1 / 3) * child,
            brain ** (1 / 3),
            fluid ** (1 / _POWER),
            child,
        )

    def tissue(self) -> dict[str, tuple[float, float, float, float]]:
        """Factors on T1, T2, PD and ADC of the tissues of the brain; empty where they are those of every adult."""
        if self.age < age_tables.GROWN:
            return age_tables.child_tissue(self.age)
        late = self.ageing > 0 and self.age > age_tables.LATE
        return age_tables.late_tissue(self.age, self.ageing) if late else {}

    def heart(self) -> HeartFunction:
        """The size of the left ventricle, for ``PatientSpec(heart=...)``; it contracts as any healthy one."""
        low, high = age_tables.HEART_AGES
        if not low <= self.age <= high:
            raise ValueError(
                f"Demographics: hearts are published for ages of {low:g} to {high:g} years, got {self.age:g}"
            )
        cavity, wall = age_tables.heart_scales(self.age, self.sex)
        return HeartFunction(cavity=cavity, wall=wall)

    def gland(self) -> float:
        """The factor on the lengths of a prostate."""
        if self.sex != "male":
            raise ValueError("Demographics: a prostate needs sex='male'")
        if self.age < age_tables.PROSTATE_AGES[0]:
            raise ValueError(
                f"Demographics: prostates are published from {age_tables.PROSTATE_AGES[0]:g} years on, got {self.age:g}"
            )
        return age_tables.prostate_scale(self.age)

    def filling(self) -> Filling:
        """``Filling.published`` of this age (25 to 75) and sex, for ``Heartbeat(filling=...)``."""
        return Filling.published(self.age, self.sex)

    def record(self, anatomy: str = "brain") -> dict[str, Any]:
        """What the record of a patient of ``anatomy`` says."""
        who: dict[str, Any] = {"age_years": float(self.age), "sex": self.sex}
        return who | _ANATOMIES[anatomy][1](self)


def _brain_record(d: Demographics) -> dict[str, Any]:
    head, brain, ventricles, _ = d.sizes()
    child = d.age < age_tables.GROWN
    tissue = d.tissue()
    out = {
        "head_scale": head, "brain_scale": brain, "ventricle_width_scale": ventricles,
        "volumes": "derived: WHO head circumference" if child else f"source: {SOURCE}",
        "shapes": "assumption", "relaxation": "that of every adult",
    }  # fmt: skip
    if child:
        out["relaxation"] = f"derived: {age_tables.SEVEN_TESLA}; between birth and adult an assumption"
    elif tissue:
        out |= {"relaxation": "assumption", "ageing_per_decade": float(d.ageing)}
    return out | ({"tissue_scale": {k: list(v) for k, v in tissue.items()}} if tissue else {})


def _heart_record(d: Demographics) -> dict[str, Any]:
    f = d.heart()
    source = "derived: 10.1186/s12968-020-00683-3"
    return {"cavity_scale": f.cavity, "wall_scale": f.wall, "volumes": source}


def _prostate_record(d: Demographics) -> dict[str, Any]:
    ml = age_tables.prostate_ml(d.age)
    return {"gland_scale": d.gland(), "mean_ml": ml, "volumes": "derived: 10.1111/bju.70169"}


def _heart_options(d: Demographics, spec: Any) -> dict[str, Any]:
    if spec.heart is not None:
        raise ValueError(
            "patient_twin: heart= and demographics= both set the size of a heart; give one of them, "
            "such as heart=dataclasses.replace(demographics.heart(), wall_motion=...)"
        )
    if "cardiomyopathy" in " ".join([spec.pathology, *(a.pathology for a in spec.also)]):
        raise ValueError(
            "patient_twin: a cardiomyopathy sets the size of the heart; leave demographics out"
        )
    return {"heart": d.heart().native()}


#: For each anatomy with an age: what it hands the renderer, and what it writes down.
_ANATOMIES: dict[str, tuple[Any, Any]] = {
    "brain": (lambda d, _: {"sizes": d.sizes(), "tissue_scale": d.tissue()}, _brain_record),
    "heart": (_heart_options, _heart_record),
    "prostate": (lambda d, _: {"gland": d.gland()}, _prostate_record),
}


def options_of(spec: Any) -> dict[str, Any]:
    """What the age and sex of the ``patient_twin.PatientSpec`` ``spec`` hand the renderer; empty without demographics."""
    given = spec.demographics
    if given is None:
        return {}
    if not isinstance(given, Demographics):
        raise TypeError(f"patient_twin: demographics is a Demographics, got {given!r}")
    if spec.anatomy not in _ANATOMIES:
        raise ValueError(
            f"patient_twin: no source gives sizes by age and sex for anatomy {spec.anatomy!r}; demographics is an option of "
            f"{sorted(_ANATOMIES)}"
        )
    return _ANATOMIES[spec.anatomy][0](given, spec)
