"""Age and sex of a patient: the size of the head, of the brain in it and of its ventricles, and how the heart fills. SIMULATED.

The volumes are regressions of 300 healthy adults of 21 to 85 years at 3 T (10.1002/brb3.3619): the volume inside the skull by
sex, and the brain and the CSF as shares of it by age and sex. The patient of the twin without demographics stands for an adult of
30 years between the sexes. How the shares become sizes is an ASSUMPTION (``docs/patient-twin.md``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from spectramr_io.heart_filling import Filling

__all__ = ["AGES", "Demographics", "brain_share", "fluid_share", "sizes_of"]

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
    """``age`` in years, 21 to 85, and ``sex``, ``male`` or ``female``, of a patient. ``PatientSpec(demographics=...)`` gives a
    brain its size; :meth:`filling` is that of the heart. Everything else that varies between patients is drawn as before."""

    age: float
    sex: str

    def __post_init__(self) -> None:
        if self.sex not in INTRACRANIAL_ML:
            raise ValueError(
                f"Demographics: sex is one of {sorted(INTRACRANIAL_ML)}, got {self.sex!r}"
            )
        low, high = AGES
        if isinstance(self.age, bool) or not (math.isfinite(self.age) and self.age >= 0):
            raise ValueError(f"Demographics: age is in years, got {self.age!r}")
        if self.age < low:
            raise ValueError(
                f"Demographics: no source gives sizes and relaxation of children and adolescents here; the values are "
                f"those of adults of {low:g} to {high:g} years, got {self.age:g}"
            )
        if self.age > high:
            raise ValueError(f"Demographics: published up to {high:g} years, got {self.age:g}")

    def sizes(self) -> tuple[float, float, float]:
        """Factors on the lengths of the head, on those of the brain inside it, and on the width of the ventricles."""
        middle = sum(INTRACRANIAL_ML.values()) / len(INTRACRANIAL_ML)
        # Of the same sex at the drawn age: the head already carries the difference between the sexes.
        brain = brain_share(self.age, self.sex) / brain_share(_DRAWN_AGE, self.sex)
        fluid = fluid_share(self.age, self.sex) / fluid_share(_DRAWN_AGE, self.sex)
        return (
            (INTRACRANIAL_ML[self.sex] / middle) ** (1 / 3),
            brain ** (1 / 3),
            fluid ** (1 / _POWER),
        )

    def filling(self) -> Filling:
        """``Filling.published`` of this age (25 to 75) and sex, for ``Heartbeat(filling=...)``."""
        return Filling.published(self.age, self.sex)

    def record(self) -> dict[str, Any]:
        """What the patient's record says."""
        head, brain, ventricles = self.sizes()
        return {
            "age_years": float(self.age), "sex": self.sex, "head_scale": head, "brain_scale": brain,
            "ventricle_width_scale": ventricles, "volumes": f"source: {SOURCE}",
            "shapes": "assumption", "relaxation": "that of every adult",
        }  # fmt: skip


def sizes_of(spec: Any) -> tuple[float, float, float] | None:
    """``Demographics.sizes`` of the ``patient_twin.PatientSpec`` ``spec``; None without demographics."""
    given = spec.demographics
    if given is None:
        return None
    if not isinstance(given, Demographics):
        raise TypeError(f"patient_twin: demographics is a Demographics, got {given!r}")
    if spec.anatomy != "brain":
        raise ValueError(
            f"patient_twin: demographics is a brain option, and anatomy is {spec.anatomy!r}; for a heart give "
            "Heartbeat(filling=demographics.filling())"
        )
    return given.sizes()
