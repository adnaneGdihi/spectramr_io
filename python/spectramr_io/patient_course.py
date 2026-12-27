"""Disease over time, from any starting :class:`TissueMaps`: a tumour, an infarct, MS lesions.

Every course is SIMULATED and predicts no patient. Time courses, rates and sizes without a named
source are assumptions. Runs on the device of the maps.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import asdict, replace
from functools import partial
from itertools import pairwise
from typing import Any

from spectramr_io import _native
from spectramr_io import patient_treatments as treatments
from spectramr_io.heterogeneous_growth import (
    HeterogeneousGrowth,
    first_visible,
    grow_heterogeneous,
    tissue_density,
)
from spectramr_io.lesion_insert import irregular_mask, lesion_ratios, paint, random_site, soften
from spectramr_io.measured_maps import table_value
from spectramr_io.tissue_maps import TissueMaps
from spectramr_io.tissue_ops import (
    blur,
    displace,
    fill,
    refuse_several,
    spacing,
    stack,
    tissue_mask,
    values_of,
    without_lesion,
)
from spectramr_io.tumour_growth import (
    DENSITY_KNOTS,
    GrowthLaw,
    GrowthParams,
    grow_tumour,
    label_compartments,
    with_tumour,
)

__all__ = ["KINDS", "course", "stroke_ratios"]

#: Share of the added cell area (the integral of the density) that pushes tissue out; the rest
#: infiltrates. An assumption.
EXPANSION = 0.5
#: Density given to the compartments of a tumour the starting maps already hold.
_DENSITY = {"oedema": 0.2, "tumour_rim": 0.85, "tumour_core": 1.0}
_PARENCHYMA = ("white_matter", "cortical_grey", "deep_grey")

#: Days at which an infarct's cavity starts and is complete, and its final share of the lesion.
CAVITY = (30.0, 90.0, 0.3)
#: Days an MS lesion grows and enhances, its residual size, and the time constant of its shrinking.
MS_ACTIVE, MS_RESIDUAL, MS_TAU = 28.0, 0.6, 56.0


def _tumour(
    maps: TissueMaps,
    days: list,
    items: tuple,
    seed: int,
    growth: HeterogeneousGrowth | None = None,
    law: GrowthLaw | None = None,
    params: GrowthParams | None = None,
) -> list[TissueMaps]:
    import torch

    base = without_lesion(maps)
    initial = None
    site = (0, 0)
    if bool((maps.lesion >= 0.5).any()):
        initial = torch.where(maps.lesion >= 0.5, _DENSITY["tumour_rim"], 0.0).float()
        for name, density in _DENSITY.items():
            initial = torch.where(tissue_mask(maps, name), density, initial)
        centre = tuple((maps.lesion >= 0.5).nonzero().float().mean(0).tolist())
    else:
        site = random_site(maps, seed, "white_matter")
        centre = tuple(float(v) for v in site)
    rim = DENSITY_KNOTS[2] if growth is None else growth.rim
    if growth is not None and initial is not None:
        initial = tissue_density(initial, growth, inverse=True)
    cavities: list[tuple[float, Any]] = []
    rates, events = [], []
    for item in items:
        if isinstance(item, treatments.Radiotherapy):
            events += [(d, lambda u, s=item.survival: (u * s, None)) for d in item.days()]
        elif isinstance(item, treatments.Chemotherapy):
            rates += item.rates()
        else:

            def resect(u: Any, item: Any = item) -> tuple[Any, Any]:
                removed = u >= rim
                if item.margin_mm:
                    wide = blur(removed, [item.margin_mm / h / 2 for h in spacing(maps)])
                    removed = wide > 0.0228  # two sigma outside a straight edge
                cavities.append((item.day, removed))
                return torch.where(removed, 0.0, u), removed

            events.append((item.day, resect))
    grow = partial(grow_tumour, params=params, law=law)
    # A lesion that ``maps`` holds keeps the draw it was grown with.
    draw = first = int(maps.record.get("tumour_redraws", 0))
    if growth is not None:
        grow = partial(grow_heterogeneous, params=params, growth=growth, seed=seed, draw=draw)

    def visits(k: int | None = None) -> list[Any]:
        cavities.clear()
        more = {} if k is None else {"draw": k}
        return grow(base, site, days, initial=initial, rates=rates, events=events, **more)

    if growth is None or initial is not None:
        densities = visits()
    else:  # an invisible visit is a young tumour; invisible at every visit is an empty target
        densities, draw = first_visible(visits, growth, DENSITY_KNOTS[1], first)
        grow = partial(grow, draw=draw)
    cell = math.prod(spacing(maps))  # an area on a slice, a volume on a stack
    start = initial if initial is not None else grow(base, site, [0.0])[0]
    cells0 = float(start.sum()) * cell
    measure = "area_mm2" if len(spacing(maps)) == 2 else "volume_mm3"
    removed_of = [(when, float(removed.sum()) * cell) for when, removed in cavities]
    for when, size in removed_of:
        if not size:
            warnings.warn(
                f"course: the surgery of day {when:g} removes nothing, as no tissue has reached the density "
                f"{rim:g} of the enhancing rim; the record says removed_{measure} 0",
                stacklevel=4,
            )
    out = []
    for day, u in zip(days, densities, strict=True):
        v = u if growth is None else tissue_density(u, growth)
        state = with_tumour(base, v, visible=DENSITY_KNOTS[1])
        state = label_compartments(state, v)
        for when, removed in cavities:
            if when <= day:
                state = fill(state, removed, values_of(base, ("csf", "ventricle"), "csf"), "csf")
                state = replace(state, lesion=state.lesion.masked_fill(removed, 0.0))
        added = EXPANSION * (float(u.sum()) * cell - cells0)
        state = displace(state, centre, added)
        extra = {"site": list(centre), f"added_{measure}": added}
        if done := [(when, size) for when, size in removed_of if when <= day]:
            extra["surgery"] = [{"day": when, f"removed_{measure}": size} for when, size in done]
        if growth is not None:
            extra["redraws"] = draw - first
        out.append(replace(state, record={**maps.record, "course": extra}))
    return out


def stroke_ratios(day: float) -> dict[str, float]:
    """T1, T2, PD and ADC of an infarct over its host ``day`` days after onset: the ADC falls
    within an hour, is pseudo-normal near day 10 and raised from day 90."""

    # Knot values come from the tissue table; the knot times are assumptions.
    hours9 = 1 + table_value("white_matter", "t2_acute_slope", 3.0) * 9 / table_value(
        "white_matter", "t2", 3.0
    )
    acute = table_value("stroke_acute", "adc_ratio", 3.0)
    sub, late = lesion_ratios("stroke_subacute"), lesion_ratios("stroke_chronic")
    knots = {
        "adc": [(0, 1), (1 / 24, acute), (4, acute),
                (10, sub["adc"]), (90, late["adc"])],
        "t2": [(0, 1), (9 / 24, hours9), (5, sub["t2"]), (10, sub["t2"]),
               (90, late["t2"])],
        "t1": [(0, 1), (9 / 24, 1), (5, sub["t1"]), (90, late["t1"])],
        "pd": [(0, 1), (9 / 24, 1), (5, sub["pd"]), (90, late["pd"])],
    }  # fmt: skip
    out = {}
    for name, points in knots.items():
        value = points[-1][1]
        for (t0, v0), (t1, v1) in pairwise(points):
            if day <= t1:
                value = v0 + (v1 - v0) * max(0.0, day - t0) / (t1 - t0)
                break
        out[name] = value
    return out


def _stroke(maps: TissueMaps, days: list, items: tuple, seed: int) -> list[TissueMaps]:
    import torch

    base = without_lesion(maps)
    region = maps.lesion >= 0.5
    if not bool(region.any()):
        site = random_site(maps, seed, "white_matter", "cortical_grey")
        # Derived: the site of the patient with seed + 1 is drawn from that number itself.
        g = torch.Generator().manual_seed(_native.derive_seed(int(seed), "stroke_radius", []))
        radius = 10.0 + 15.0 * float(torch.rand((), generator=g))
        nx = maps.pd.shape[-1]
        side = torch.arange(nx, device=maps.pd.device) >= nx // 2
        region = irregular_mask(maps, site, radius, seed=seed)
        region &= tissue_mask(maps, *_PARENCHYMA) & (side if site[-1] >= nx // 2 else ~side)
    alpha = soften(maps, region, 1.0)
    n = int(region.sum())
    steps = spacing(maps)
    size = n * math.prod(steps)
    # The radius of the disc or ball as large as the lesion.
    radius_mm = math.sqrt(size / math.pi) if len(steps) == 2 else (0.75 * size / math.pi) ** (1 / 3)
    deep = blur(region, [0.35 * radius_mm / h for h in steps])
    depth = torch.where(region, deep, -1.0).flatten()
    order = depth.topk(n).indices
    fluid = values_of(base, ("csf", "ventricle"), "csf")
    out = []
    for day in days:
        state = paint(base, alpha, stroke_ratios(day), None, "stroke")
        ramp = min(1.0, max(0.0, (day - CAVITY[0]) / (CAVITY[1] - CAVITY[0])))
        cavity = torch.zeros_like(depth, dtype=torch.bool)
        cavity[order[: round(CAVITY[2] * ramp * n)]] = True
        state = fill(state, cavity.reshape(region.shape), fluid, "csf")
        out.append(
            replace(state, record={**maps.record, "course": {"cavity_cells": int(cavity.sum())}})
        )
    return out


def _ms(maps: TissueMaps, days: list, items: tuple, seed: int) -> list[TissueMaps]:
    import torch

    g = torch.Generator().manual_seed(int(seed))
    count = 3 + int(torch.randint(6, (), generator=g))
    draws = torch.rand(count, 2, generator=g, dtype=torch.float64).tolist()
    lesions = []
    for k, (onset, size) in enumerate(draws):
        lesion_seed = (int(seed) * 1009 + k) % 2**63
        site = random_site(maps, lesion_seed, "white_matter")
        lesions.append((0.0 if k == 0 else 365 * onset, 2.0 + 4.0 * size, site, lesion_seed))
    ratios = lesion_ratios("ms_lesion")
    white = tissue_mask(maps, "white_matter")
    out = []
    for day in days:
        groups = {"ms_lesion": torch.zeros_like(white), "ms_enhancing": torch.zeros_like(white)}
        shown = []
        for onset, peak, site, lesion_seed in lesions:
            age = day - onset
            if age <= 0:
                continue
            active = age <= MS_ACTIVE
            size = (
                age / MS_ACTIVE
                if active
                else (MS_RESIDUAL + (1 - MS_RESIDUAL) * math.exp(-(age - MS_ACTIVE) / MS_TAU))
            )
            mask = irregular_mask(maps, site, peak * size, seed=lesion_seed) & white
            groups["ms_enhancing" if active else "ms_lesion"] |= mask
            shown.append({"onset_day": onset, "radius_mm": peak * size, "enhancing": active})
        state = maps
        for label, mask in groups.items():
            state = paint(state, soften(maps, mask, 0.5), ratios, "white_matter", label)
        out.append(replace(state, record={**maps.record, "course": {"lesions": shown}}))
    return out


#: kind to its builder and whether it takes treatments.
KINDS = {"tumour": (_tumour, True), "stroke": (_stroke, False), "multiple_sclerosis": (_ms, False)}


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
) -> tuple[Any, ...]:
    """The maps at each of ``days`` (ascending, from the start of the course) of a disease ``kind``
    (one of :data:`KINDS`). A lesion ``maps`` already holds is where a tumour or infarct starts.

    ``maps`` is one slice, a Slab or a sequence of slices (``render_volume``); each day comes back
    as the same type, and on the last two the lesion is one body that grows through the slices.

    ``treatment`` (tumour only) is a name of :data:`patient_treatments.TREATMENTS`, one of its
    classes, or a sequence of them. What a surgery took out is in ``record["course"]["surgery"]``; one that
    finds no tissue dense enough takes nothing, and warns. ``growth`` (tumour only) grows it with
    :func:`grow_heterogeneous`, its fields drawn from ``seed``. ``law`` and ``params`` (tumour
    only) are those of :func:`grow_tumour`.
    """
    if kind not in KINDS:
        raise ValueError(f"course: unknown kind '{kind}'; known {sorted(KINDS)}")
    build, treated = KINDS[kind]
    items = treatments.resolve(treatment)
    if items and not treated:
        raise ValueError(f"course: kind '{kind}' takes no treatment")
    if growth is not None:
        if kind != "tumour":
            raise ValueError(f"course: kind '{kind}' takes no growth")
        build = partial(build, growth=growth)
    if law is not None or params is not None:
        if kind != "tumour":
            raise ValueError(f"course: kind '{kind}' takes no growth law or parameters")
        if law is not None and growth is not None:
            raise ValueError("course: give a law or heterogeneous growth, not both")
        build = partial(build, law=law, params=params)
    days = [float(d) for d in days]
    if not days or days != sorted(days) or not all(math.isfinite(d) and d >= 0 for d in days):
        raise ValueError(f"course: days must be finite, ascending and not negative, got {days}")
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
            **state.record["course"],
        }
        out.append(restore(state, lambda r, note=note: {**r, "course": note}))
    return tuple(out)
