"""Dementia over the years: one patient rendered at a severity that rises, so that no tissue moves by chance. SIMULATED.

The hippocampus loses 4.66 % of its volume a year in Alzheimer's disease and 1.41 % in health (95 % intervals 3.92 to 5.40 and
0.52 to 2.30; Barnes et al. 2009, doi:10.1016/j.neurobiolaging.2008.01.010). What else is lost with it follows the
twin's table of severity (``patient/atrophy.rs``), an ASSUMPTION, and so is a loss that is linear in time.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

__all__ = ["HIPPOCAMPUS_PER_YEAR", "DementiaCourse", "dementia_course"]

#: Share of the volume of the hippocampus that is lost in a year.
HIPPOCAMPUS_PER_YEAR = {"alzheimer": 0.0466, "ageing": 0.0141}
#: Share of the hippocampus that a severity of 1 takes in the temporal pattern of the twin.
_AT_ONE = 0.3


@dataclass(frozen=True)
class DementiaCourse:
    """``per_year`` is the share of the hippocampus lost each year, a number or a name of :data:`HIPPOCAMPUS_PER_YEAR`;
    ``start`` the severity at year 0. The other patterns of the twin keep the pace in severity."""

    per_year: str | float = "alzheimer"
    start: float = 0.1

    def __post_init__(self) -> None:
        if isinstance(self.per_year, str):
            if self.per_year not in HIPPOCAMPUS_PER_YEAR:
                raise ValueError(
                    f"DementiaCourse: per_year {self.per_year!r} is not a number or one of {sorted(HIPPOCAMPUS_PER_YEAR)}"
                )
        elif not 0 <= self.per_year < 0.3:
            raise ValueError(f"DementiaCourse: per_year must be in [0, 0.3), got {self.per_year}")
        if not 0 < self.start <= 1:
            raise ValueError(f"DementiaCourse: start must be in (0, 1], got {self.start}")

    def severity(self, year: float) -> float:
        """The severity ``year`` years after the start; refused past 1, where the twin has no anatomy."""
        if not (math.isfinite(year) and year >= 0):
            raise ValueError(f"dementia_course: years must be finite and not negative, got {year}")
        rate = (
            HIPPOCAMPUS_PER_YEAR[self.per_year] if isinstance(self.per_year, str) else self.per_year
        )
        # The yearly share is of what is there at the start.
        at = self.start + rate * year * (1.0 - _AT_ONE * self.start) / _AT_ONE
        if at > 1.0:
            raise ValueError(
                f"dementia_course: year {year:g} reaches a severity of {at:.2f}, above 1; start earlier, or stop before"
            )
        return at


def dementia_course(
    spec: Any,
    years: Sequence[float],
    render: Callable[[Any], Any],
    course: DementiaCourse | None = None,
) -> tuple[Any, ...]:
    """``render(spec)`` of the patient ``spec`` (a ``PatientSpec`` whose ``pathology`` is ``dementia``) at each of ``years``:
    ``render`` is a call of ``render_patient`` or ``render_volume`` with everything but the patient.

    The result may be fed to ``patient_course.course`` for a lesion that comes on top."""
    from spectramr_io.patient_twin import PatientSpec

    if not isinstance(spec, PatientSpec) or spec.pathology != "dementia":
        raise ValueError("dementia_course: needs a PatientSpec with the pathology 'dementia'")
    if spec.severity is not None:
        raise ValueError(
            "dementia_course: the course sets the severity; give DementiaCourse(start=)"
        )
    course = course or DementiaCourse()
    out = []
    for year in years:
        level = course.severity(float(year))
        note = {"kind": "dementia", "year": float(year), "severity": level, "per_year": course.per_year,
                "start": course.start, "simulated": "SIMULATED", "values": "assumption"}  # fmt: skip

        def told(m: Any, note: dict = note) -> Any:
            return replace(m, record={**m.record, "course": note})

        got = render(replace(spec, severity=level))
        out.append(tuple(map(told, got)) if isinstance(got, (tuple, list)) else told(got))
    return tuple(out)
