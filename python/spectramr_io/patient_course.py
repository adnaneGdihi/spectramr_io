"""Disease over time, from any starting :class:`TissueMaps`: a tumour, an infarct, MS lesions, a bleeding.

Every course is SIMULATED and predicts no patient. Time courses, rates and sizes without a named
source are assumptions. Runs on the device of the maps.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from typing import Any

from spectramr_io import patient_treatments as treatments
from spectramr_io.haemorrhage import Bleeding, bled_course, haemorrhage_course
from spectramr_io.heterogeneous_growth import HeterogeneousGrowth
from spectramr_io.ms_course import ms_course
from spectramr_io.stroke_course import stroke_course, stroke_ratios
from spectramr_io.tissue_ops import refuse_several, stack
from spectramr_io.tumour_course import tumour_course
from spectramr_io.tumour_growth import GrowthLaw, GrowthParams

__all__ = ["KINDS", "Bleeding", "Kind", "course", "stroke_ratios"]


@dataclass(frozen=True)
class Kind:
    """A disease with a course: ``build(maps, days, treatments, seed)`` gives its states. ``treated``: it takes
    treatments. ``grows``: it takes ``growth``, ``law`` and ``params``. ``bleeds``: the labels it may bleed
    into, in the order of preference."""

    build: Callable[..., list]
    treated: bool = False
    grows: bool = False
    bleeds: tuple[str, ...] = ()


KINDS = {
    "tumour": Kind(tumour_course, True, True, ("tumour_core", "tumour_rim", "oedema")),
    "stroke": Kind(stroke_course, bleeds=("stroke",)),
    "multiple_sclerosis": Kind(ms_course),
    "haemorrhage": Kind(haemorrhage_course),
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
    day on.
    """
    if kind not in KINDS:
        raise ValueError(f"course: unknown kind '{kind}'; known {sorted(KINDS)}")
    row = KINDS[kind]
    build = row.build
    items = treatments.resolve(treatment)
    if items and not row.treated:
        raise ValueError(f"course: kind '{kind}' takes no treatment")
    if growth is not None:
        if not row.grows:
            raise ValueError(f"course: kind '{kind}' takes no growth")
        build = partial(build, growth=growth)
    if law is not None or params is not None:
        if not row.grows:
            raise ValueError(f"course: kind '{kind}' takes no growth law or parameters")
        if law is not None and growth is not None:
            raise ValueError("course: give a law or heterogeneous growth, not both")
        build = partial(build, law=law, params=params)
    days = [float(d) for d in days]
    if not days or days != sorted(days) or not all(math.isfinite(d) and d >= 0 for d in days):
        raise ValueError(f"course: days must be finite, ascending and not negative, got {days}")
    if bleeding is not None:
        if not isinstance(bleeding, Bleeding):
            raise TypeError(f"course: bleeding is a Bleeding, got {bleeding!r}")
        if not row.bleeds:
            raise ValueError(f"course: kind '{kind}' takes no bleeding")
        build = partial(bled_course, build, bleeding, row.bleeds)
    volume, restore = stack(maps, "course")
    refuse_several(volume, "course")
    states = build(volume, days, items, seed)
    out = []
    for day, state in zip(days, states, strict=True):
        note = {
            "simulated": "SIMULATED",
            "kind": kind,
            "day": day,
            "seed": int(seed),
            "treatment": treatments.record(items),
            "values": "assumption",
            **({} if growth is None else {"growth": asdict(growth)}),
            **({} if law is None else {"growth": "a law tabulated over u"}),
            **({} if bleeding is None else {"bleeding": asdict(bleeding)}),
            **state.record["course"],
        }
        out.append(restore(state, lambda r, note=note: {**r, "course": note}))
    return tuple(out)
