"""Disease over time, from any starting :class:`TissueMaps`: a tumour, an infarct, MS lesions, a bleeding, the
white-matter disease of age, or several of them together. The years of a dementia are :mod:`dementia_course`.

Every course is SIMULATED and predicts no patient. Time courses, rates and sizes without a named
source are assumptions. Runs on the device of the maps.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from typing import Any

from spectramr_io import _native
from spectramr_io import patient_treatments as treatments
from spectramr_io.course_together import held_by, together
from spectramr_io.haemorrhage import Bleeding, bled_course, haemorrhage_course
from spectramr_io.heterogeneous_growth import HeterogeneousGrowth
from spectramr_io.ms_course import ms_course
from spectramr_io.stroke_course import StrokeCourse, stroke_course, stroke_ratios
from spectramr_io.tissue_ops import refuse_several, stack
from spectramr_io.tumour_course import tumour_course
from spectramr_io.tumour_growth import GrowthLaw, GrowthParams
from spectramr_io.white_matter_course import WhiteMatterCourse, white_matter_course

__all__ = [
    "KINDS", "Bleeding", "CourseDisease", "Kind", "StrokeCourse", "WhiteMatterCourse", "course", "stroke_ratios",
]  # fmt: skip


@dataclass(frozen=True)
class Kind:
    """A disease with a course: ``build(maps, days, treatments, seed)`` gives its states. ``treated``: it takes
    treatments. ``grows``: it takes ``growth``, ``law`` and ``params``. ``bleeds``: the labels it may bleed
    into, in the order of preference. ``options``: the class of its ``options``."""

    build: Callable[..., list]
    treated: bool = False
    grows: bool = False
    bleeds: tuple[str, ...] = ()
    options: type | None = None


KINDS = {
    "tumour": Kind(tumour_course, True, True, ("tumour_core", "tumour_rim", "oedema")),
    "stroke": Kind(stroke_course, bleeds=("stroke",), options=StrokeCourse),
    "multiple_sclerosis": Kind(ms_course),
    "haemorrhage": Kind(haemorrhage_course),
    "white_matter_disease": Kind(white_matter_course, options=WhiteMatterCourse),
}


@dataclass(frozen=True)
class CourseDisease:
    """One disease of a :func:`course`: a kind of :data:`KINDS` and what ``course`` takes for it."""

    kind: str
    treatment: Any = None
    growth: HeterogeneousGrowth | None = None
    law: GrowthLaw | None = None
    params: GrowthParams | None = None
    bleeding: Bleeding | None = None
    options: Any = None

    def builder(self) -> Callable[..., list]:
        """The function ``(maps, days, seed)`` of its states; refuses by name what the kind does not take."""
        kind = self.kind
        if kind not in KINDS:
            raise ValueError(f"course: unknown kind '{kind}'; known {sorted(KINDS)}")
        row = KINDS[kind]
        build, items = row.build, treatments.resolve(self.treatment)
        if items and not row.treated:
            raise ValueError(f"course: kind '{kind}' takes no treatment")
        if self.growth is not None:
            if not row.grows:
                raise ValueError(f"course: kind '{kind}' takes no growth")
            build = partial(build, growth=self.growth)
        if self.law is not None or self.params is not None:
            if not row.grows:
                raise ValueError(f"course: kind '{kind}' takes no growth law or parameters")
            if self.law is not None and self.growth is not None:
                raise ValueError("course: give a law or heterogeneous growth, not both")
            build = partial(build, law=self.law, params=self.params)
        if self.options is not None:
            if row.options is None:
                raise ValueError(f"course: kind '{kind}' takes no options")
            if not isinstance(self.options, row.options):
                raise TypeError(
                    f"course: the options of '{kind}' are a {row.options.__name__}, got {self.options!r}"
                )
            build = partial(build, options=self.options)
        if self.bleeding is not None:
            if not isinstance(self.bleeding, Bleeding):
                raise TypeError(f"course: bleeding is a Bleeding, got {self.bleeding!r}")
            if not row.bleeds:
                raise ValueError(f"course: kind '{kind}' takes no bleeding")
            build = partial(bled_course, build, self.bleeding, row.bleeds)
        return lambda maps, days, seed: build(maps, days, items, seed)

    def note(self) -> dict:
        """What the record of a course says of its settings."""
        return {
            "kind": self.kind,
            "treatment": treatments.record(treatments.resolve(self.treatment)),
            "values": "assumption",
            **({} if self.growth is None else {"growth": asdict(self.growth)}),
            **({} if self.law is None else {"growth": "a law tabulated over u"}),
            **({} if self.bleeding is None else {"bleeding": asdict(self.bleeding)}),
        }


def course(
    maps: Any,
    days: Sequence[float],
    *,
    kind: str,
    treatment: Any = None,
    seed: int,
    growth: HeterogeneousGrowth | None = None,
    law: GrowthLaw | None = None,
    params: GrowthParams | None = None,
    bleeding: Bleeding | None = None,
    options: Any = None,
    also: Sequence[CourseDisease] = (),
) -> tuple[Any, ...]:
    """The maps at each of ``days`` (ascending, from the start of the course) of a disease ``kind``
    (one of :data:`KINDS`). A lesion ``maps`` already holds is where a tumour, infarct or haemorrhage starts.
    The state of a day does not depend on the days that come after it.

    ``maps`` is one slice, a Slab or a sequence of slices (``render_volume``); each day comes back
    as the same type, and on the last two the lesion is one body that grows through the slices.

    ``treatment`` (tumour only) is a name of :data:`patient_treatments.TREATMENTS`, one of its
    classes, or a sequence of them. What a surgery took out is in ``record["course"]["surgery"]``; one that
    finds no tissue dense enough takes nothing, and warns. ``growth`` (tumour only) grows it with
    :func:`grow_heterogeneous`, its fields drawn from ``seed``. ``law`` and ``params`` (tumour
    only) are those of :func:`grow_tumour`. ``bleeding`` (tumour and stroke) puts blood into the lesion from its
    day on. ``options`` are those of the kind: a :class:`StrokeCourse` or a :class:`WhiteMatterCourse`.

    ``also`` holds further diseases that develop at the same time (:mod:`course_together`), each as if it were alone but
    for the mass effect and the overlap of the others. Then ``maps`` may hold several diseases
    (``PatientSpec(also=)``): each of them must be one of the course.
    """
    one = CourseDisease(kind, treatment, growth, law, params, bleeding, options)
    if any(not isinstance(d, CourseDisease) for d in also):
        raise TypeError(f"course: also holds CourseDisease entries, got {also!r}")
    diseases = (one, *also)
    if len({d.kind for d in diseases}) < len(diseases):
        raise ValueError(f"course: a kind is given twice in {[d.kind for d in diseases]}")
    builds = [d.builder() for d in diseases]
    days = [float(d) for d in days]
    if not days or days != sorted(days) or not all(math.isfinite(d) and d >= 0 for d in days):
        raise ValueError(f"course: days must be finite, ascending and not negative, got {days}")
    volume, restore = stack(maps, "course")
    if len(diseases) == 1:
        refuse_several(volume, "course")
        states = builds[0](volume, days, seed)
    else:
        parts = {}
        for k, (d, build) in enumerate(zip(diseases, builds, strict=True)):
            own = int(seed) if k == 0 else _native.derive_seed(int(seed), "course_also", [d.kind])
            parts[d.kind] = build(held_by(volume, d.kind, tuple(KINDS)), days, own)
        states = together(volume, parts, [d.note() for d in diseases])
    out = []
    for day, state in zip(days, states, strict=True):
        note = {"simulated": "SIMULATED", "day": day, "seed": int(seed), **one.note(), **state.record["course"]}
        out.append(restore(state, lambda r, note=note: {**r, "course": note}))
    return tuple(out)
