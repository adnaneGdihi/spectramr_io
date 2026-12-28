"""A tumour over time: living cells that grow and spread, dead ones that radiotherapy leaves and the body
clears, surgery, and the tissue that the whole pushes aside.

The living cells follow :mod:`tumour_growth`. That equation has no necrosis and lets a small dense tumour
thin out, so two things are kept beside it: the tumour the maps already hold does not recede unless a
treatment kills it, and killed cells stay until they are cleared. SIMULATED; rates are assumptions unless
named otherwise. Runs on the device of the maps.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import replace
from functools import partial
from typing import Any

from spectramr_io import patient_treatments as treatments
from spectramr_io.heterogeneous_growth import (
    HeterogeneousGrowth,
    first_visible,
    grow_heterogeneous,
    tissue_density,
)
from spectramr_io.lesion_insert import random_site
from spectramr_io.tissue_maps import TissueMaps
from spectramr_io.tissue_ops import blur, displace, fill, spacing, values_of, without_lesion
from spectramr_io.tumour_growth import (
    DENSITY_KNOTS,
    GrowthLaw,
    GrowthParams,
    grow_tumour,
    label_compartments,
    with_tumour,
)
from spectramr_io.tumour_start import held_density

__all__ = ["EXPANSION", "NECROTIC", "tumour_course"]

#: Share of the added cell area (the integral of the density) that pushes tissue out; the rest
#: infiltrates. An assumption.
EXPANSION = 0.5
#: Density of dead cells from which tissue looks like the necrotic core, where they outnumber the living ones.
#: An assumption.
NECROTIC = 0.3


class _Cells:
    """What the treatments ``items`` do to the density, and the cells that the growth equation does not
    hold: the tumour ``held`` at the start and the ``dead`` ones."""

    def __init__(self, items: tuple, held: Any, days: list, rim: float, widths: list) -> None:
        self.held, self.rim, self.widths = held, rim, widths
        self.radiation = [i for i in items if isinstance(i, treatments.Radiotherapy)]
        self.surgery = [i for i in items if isinstance(i, treatments.Surgery)]
        drugs = [i for i in items if isinstance(i, treatments.Chemotherapy)]
        self.rates = [rate for i in drugs for rate in i.rates()]
        self.days = days
        self.events: list[tuple[float, Any]] = [
            (day, partial(self._irradiate, i, day)) for i in self.radiation for day in i.days()
        ]
        self.events += [(i.day, partial(self._resect, i)) for i in self.surgery]
        self.reset()

    def reset(self) -> None:
        #: ``(day, mask)`` of each surgery done.
        self.cavities: list[tuple[float, Any]] = []
        self.share = 1.0  # of the cells held at the start, what the fractions so far have left
        self.dead: list[tuple[float, float, Any]] = []  # (day, time constant, density then)

    def _drugged(self, day: float) -> float:
        """What the drugs have left of the held cells by ``day``."""
        spent = sum(k * max(0.0, min(day, stop) - start) for start, stop, k in self.rates)
        return math.exp(-spent)

    def _living(self, u: Any, day: float, share: float) -> Any:
        import torch

        return u if self.held is None else torch.maximum(u, self.held * share * self._drugged(day))

    def dead_on(self, day: float) -> Any:
        """The density of dead cells on ``day``, None if none ever died."""
        latest = {tau: (when, dead) for when, tau, dead in self.dead if when <= day}
        left = [dead * math.exp(-(day - when) / tau) for tau, (when, dead) in latest.items()]
        return sum(left) if left else None

    def on(self, u: Any, day: float) -> tuple[Any, Any]:
        """The density of all cells on ``day``, where ``u`` is that of the equation, and of the dead."""
        fractions = [(when, i.survival) for i in self.radiation for when in i.days()]
        living = self._living(u, day, math.prod(s for when, s in fractions if when <= day))
        dead = self.dead_on(day)
        out = living if dead is None else (living + dead).clamp(max=1.0)
        for when, removed in self.cavities:
            if when <= day:
                out = out.masked_fill(removed, 0.0)
        return out, dead

    def _irradiate(self, item: Any, day: float, u: Any) -> tuple[Any, None]:
        if tau := item.clearance_days:
            killed = self._living(u, day, self.share) * (1 - item.survival)
            before = [(when, dead) for when, t, dead in self.dead if t == tau]
            if before:
                when, dead = before[-1]
                killed = killed + dead * math.exp(-(day - when) / tau)
                if not any(when <= d < day for d in self.days):  # no visit will ask for it
                    self.dead = [e for e in self.dead if e[1] != tau or e[0] != when]
            self.dead.append((day, tau, killed.clamp(max=1.0)))
        self.share *= item.survival
        return u * item.survival, None

    def _resect(self, item: Any, u: Any) -> tuple[Any, Any]:
        import torch

        total, _ = self.on(u, item.day)
        removed = total >= self.rim
        if item.margin_mm:
            wide = blur(removed, [item.margin_mm * w for w in self.widths])
            removed = wide > 0.0228  # two sigma outside a straight edge
        self.cavities.append((item.day, removed))
        return torch.where(removed, 0.0, u), removed


def _start(maps: TissueMaps, seed: int, params: Any, growth: Any) -> tuple[Any, Any, Any, tuple]:
    """``(maps without the tumour, its density or None, the site of a new one, its centre)``."""
    base = without_lesion(maps)
    if not bool((maps.lesion >= 0.5).any()):
        site = random_site(maps, seed, "white_matter")
        return base, None, site, tuple(float(v) for v in site)
    knots = DENSITY_KNOTS if growth is None else (0.0, DENSITY_KNOTS[1], growth.rim, growth.core)
    centre = tuple((maps.lesion >= 0.5).nonzero().float().mean(0).tolist())
    return base, held_density(maps, base, params, knots), (0, 0), centre


def tumour_course(
    maps: TissueMaps,
    days: list,
    items: tuple,
    seed: int,
    growth: HeterogeneousGrowth | None = None,
    law: GrowthLaw | None = None,
    params: GrowthParams | None = None,
) -> list[TissueMaps]:
    """The tumour that ``maps`` hold, or one seeded from ``seed``, on each of ``days`` under the treatments
    ``items``."""
    import torch

    base, initial, site, centre = _start(maps, seed, params, growth)
    visible = DENSITY_KNOTS[1]
    rim = DENSITY_KNOTS[2] if growth is None else growth.rim
    held = None if initial is None else torch.where(initial >= visible, initial, 0.0)
    cells = _Cells(items, held, days, rim, [0.5 / h for h in spacing(maps)])
    grow: Any = partial(grow_tumour, params=params, law=law)
    # A lesion that ``maps`` holds keeps the draw it was grown with.
    draw = first = int(maps.record.get("tumour_redraws", 0))
    if growth is not None:
        grow = partial(grow_heterogeneous, params=params, growth=growth, seed=seed, draw=draw)

    def visits(k: int | None = None) -> list[Any]:
        cells.reset()
        more: dict[str, Any] = {} if k is None else {"draw": k}
        return grow(
            base, site, days, initial=initial, rates=cells.rates, events=cells.events, **more
        )

    if growth is None or initial is not None:
        densities = visits()
    else:  # an invisible visit is a young tumour; invisible at every visit is an empty target
        densities, draw = first_visible(visits, growth, visible, first)
        grow = partial(grow, draw=draw)
    cell = math.prod(spacing(maps))  # an area on a slice, a volume on a stack
    start = initial if initial is not None else grow(base, site, [0.0])[0]
    cells0 = float(start.sum()) * cell
    measure = "area_mm2" if len(spacing(maps)) == 2 else "volume_mm3"
    removed_of = [(when, float(removed.sum()) * cell) for when, removed in cells.cavities]
    _warn_of_nothing(removed_of, rim, measure)
    fluid = values_of(base, ("csf", "ventricle"), "csf")
    out = []
    for day, u in zip(days, densities, strict=True):
        total, dead = cells.on(u, day)
        v = total if growth is None else tissue_density(total, growth)
        extra = {"site": list(centre)}
        if dead is not None:
            necrotic = (dead >= NECROTIC) & (2 * dead > total) & (total > 0)
            v = torch.where(necrotic, v.clamp(min=DENSITY_KNOTS[3]), v)
            extra[f"necrotic_{measure}"] = float(necrotic.sum()) * cell
        state = label_compartments(with_tumour(base, v, visible=visible), v)
        for when, removed in cells.cavities:
            if when <= day:
                state = fill(state, removed, fluid, "csf")
                state = replace(state, lesion=state.lesion.masked_fill(removed, 0.0))
        added = EXPANSION * (float(total.sum()) * cell - cells0)
        state = displace(state, centre, added)
        extra[f"added_{measure}"] = added
        extra["pushes"] = [[list(centre), added]]
        if done := [(when, size) for when, size in removed_of if when <= day]:
            extra["surgery"] = [{"day": when, f"removed_{measure}": size} for when, size in done]
        if growth is not None:
            extra["redraws"] = draw - first
        out.append(replace(state, record={**maps.record, "course": extra}))
    return out


def _warn_of_nothing(removed_of: list[tuple[float, float]], rim: float, measure: str) -> None:
    for when, size in removed_of:
        if not size:
            warnings.warn(
                f"course: the surgery of day {when:g} removes nothing, as no tissue has reached the density "
                f"{rim:g} of the enhancing rim; the record says removed_{measure} 0",
                stacklevel=4,
            )
