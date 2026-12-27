r"""The protons of tissue that exchange with its water: a bound (macromolecular) pool and dissolved
amide, guanidinium, amine and relayed-Overhauser pools, which ``saturation_scan`` saturates.

:func:`tissue_pools` gives them as maps, one value per label of :class:`TissueMaps`. A pool is its
**ratio**, protons of the pool per proton of water, its **rate** to water in 1/s, its T1 and T2,
and its place in ppm from water, positive downfield. The rate from water to the pool is the ratio times
that. The bound fraction of the literature is ``ratio / (1 + ratio)``.

Every value is listed by :func:`pool_table` with its status: ``source``, ``derived`` or
``assumption``. The record names the assumptions a patient rests on, and ``measured=`` refuses them.
A label without values is refused by name, never filled in. ``pool_spread`` lets them
differ between patients and within a tissue. SIMULATED data.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from spectramr_io import _native
from spectramr_io.pool_spread import Spread, check_spread, spread_rows, varied
from spectramr_io.pool_values import BOUND, FIELDS_T, SOLUTES, TABLES, Solute
from spectramr_io.tissue_maps import fat_cells

__all__ = [
    "FIELDS_T",
    "SOLUTES",
    "TABLES",
    "Solute",
    "TissuePools",
    "check_pools",
    "pool_table",
    "tissue_pools",
]

#: What ``tissue_pools`` takes unless told otherwise.
DEFAULT_SOLUTES = ("amide", "guanidinium", "noe")
#: Degenerated cartilage lies below 100 ms, joint fluid above 300 ms at any field.
_FLUID_T2_MS = 200.0
LINESHAPES = ("super_lorentzian", "gaussian", "lorentzian")


def _pools(table: str) -> dict[str, dict[str, tuple[float, str, str]]]:
    if table not in TABLES:
        raise ValueError(f"unknown table {table!r} of pools; known: {list(TABLES)}")
    return TABLES[table]


def pool_table(table: str = "standard") -> list[dict]:
    """Every value of ``table``, one of :data:`TABLES`: ``name``, ``quantity``, ``value``, ``unit``, ``status``, ``reference``; after them the
    spreads that ``pool_cv="table"`` (``<quantity>_cv``) and ``pool_spatial_cv="table"`` take."""
    units = {"rate": "1/s", "us": "us", "ppm": "ppm", "ratio": "1"}
    return [
        {
            "name": n,
            "quantity": q,
            "value": v,
            "unit": units[q.rsplit("_", 1)[1]],
            "status": s,
            "reference": r,
        }
        for n, row in _pools(table).items()
        for q, (v, s, r) in row.items()
    ] + spread_rows()


@dataclass(frozen=True)
class TissuePools:
    """``values`` float32 ``(4 + 2 S, h, w)`` on the maps' device: ratio, rate (1/s), T2 (us) and ppm of the
    bound pool, then ratio and rate of each of ``solutes`` (name to :class:`Solute`). ``lineshape`` of
    the bound pool is ``super_lorentzian``, ``gaussian`` or ``lorentzian``."""

    values: Any
    solutes: Mapping[str, Solute]
    field_t: float
    lineshape: str = "super_lorentzian"
    bound_t1_ms: float = 1000.0
    record: dict = field(default_factory=dict)
    simulated: bool = True

    def __post_init__(self) -> None:
        _check_lineshape(self.lineshape)

    @property
    def bound_fraction(self) -> Any:
        """Protons of the bound pool over all, ``(h, w)``."""
        return self.values[0] / (1.0 + self.values[0])

    def ratio(self, solute: str) -> Any:
        """Protons of ``solute`` per proton of water, ``(h, w)``."""
        if solute not in self.solutes:
            raise ValueError(f"no solute {solute!r} in these pools; they hold {list(self.solutes)}")
        return self.values[4 + 2 * list(self.solutes).index(solute)]

    def by_line(self) -> Any:
        """``values`` with a ratio and a rate for every line of a solute."""
        import torch

        rows = [self.values[:4]]
        for i, solute in enumerate(self.solutes.values()):
            count = len(solute.positions)
            ratio, rate = self.values[4 + 2 * i], self.values[5 + 2 * i]
            rows += [torch.stack((ratio / count, rate))] * count
        return torch.cat(rows)


def _row(
    table: str, name: str, given: Mapping[str, float], wanted: Sequence[str]
) -> list[float] | None:
    """The values of label ``name`` with the caller's in front, or None where one is unknown."""
    known = {q: v[0] for q, v in TABLES[table].get(name, {}).items()} | dict(given)
    if any(q not in known for q in wanted):
        return None
    return [float(known[q]) for q in wanted]


def _check_lineshape(name: str) -> None:
    if name not in LINESHAPES:
        raise ValueError(f"unknown lineshape {name!r}; known: {list(LINESHAPES)}")


def assumed(
    label: str,
    wanted: Sequence[str],
    values: Mapping[str, Mapping[str, float]] | None = None,
    table: str = "standard",
) -> list[str]:
    """Those of the quantities ``wanted`` that are assumptions for ``label`` and not in ``values``. A tissue
    taken to have no pool at all has none."""
    row = TABLES[table].get(label, {})
    if not any(v for q, (v, _, _) in row.items() if q.endswith("_ratio")):
        return []
    given = (values or {}).get(label, {})
    return [q for q in wanted if q not in given and row[q][1] == "assumption"]


def _by_species(maps: Any) -> Any:
    """``maps`` with labels of their own for cells that lie in a lesion but are not its tissue: fluid where
    cartilage is lost, and the fat of a fatty liver."""
    import torch

    if not {"cartilage_damage", "fatty_liver"} & set(maps.label_names):
        return maps
    names, labels = tuple(maps.label_names), maps.labels
    for of, name, there in (
        ("cartilage_damage", "fluid", maps.t2_ms > _FLUID_T2_MS),
        ("fatty_liver", "fat", fat_cells(maps)),
    ):
        if of in names:
            if name not in names:
                names += (name,)
            mark = torch.full_like(labels, names.index(name))
            labels = torch.where((labels == names.index(of)) & there, mark, labels)
    return replace(maps, labels=labels, label_names=names)


def check_pools(
    field_t: float,
    solutes: Sequence[str] = DEFAULT_SOLUTES,
    lineshape: str = "super_lorentzian",
    values: Mapping[str, Mapping[str, float]] | None = None,
    extrapolate: bool = False,
    pool_cv: Spread | None = None,
    pool_spatial_cv: Spread | None = None,
    pool_length_mm: float | None = None,
    measured: Sequence[str] = (),
    table: str = "standard",
) -> None:
    """Raise what :func:`tissue_pools` refuses before it looks at a patient."""
    _check_lineshape(lineshape)
    _pools(table)
    check_spread(pool_cv, pool_spatial_cv, pool_length_mm)
    if unknown := sorted(set(solutes) - set(SOLUTES)):
        raise ValueError(f"unknown solutes {unknown}; known: {sorted(SOLUTES)}")
    if len(set(solutes)) != len(solutes):
        raise ValueError(f"solutes must be distinct, got {tuple(solutes)}")
    if not FIELDS_T[0] <= field_t <= FIELDS_T[1] and not extrapolate:
        raise ValueError(
            f"tissue_pools: the values hold from {FIELDS_T[0]} to {FIELDS_T[1]} T, not at {field_t} T; "
            "extrapolate=True uses them there"
        )
    every = {q for row in TABLES[table].values() for q in row}
    if isinstance(measured, str) or (wrong := sorted(set(measured) - every)):
        raise ValueError(
            f"tissue_pools: measured holds quantities of {sorted(every)}, got {measured!r}"
        )
    for label, row in (values or {}).items():
        if label not in _native.patient_labels():
            raise ValueError(f"tissue_pools: unknown label {label!r}")
        if wrong := sorted(set(row) - every):
            raise ValueError(f"tissue_pools: unknown quantities {wrong}; known: {sorted(every)}")
        if bad := [q for q, v in row.items() if not math.isfinite(v)]:
            raise ValueError(f"tissue_pools: {bad} of {label} must be finite")
        if bad := [q for q, v in row.items() if v < 0 and q != "bound_ppm"]:
            raise ValueError(f"tissue_pools: {bad} of {label} must not be negative")


def tissue_pools(
    maps: Any,
    *,
    solutes: Sequence[str] = DEFAULT_SOLUTES,
    values: Mapping[str, Mapping[str, float]] | None = None,
    lineshape: str = "super_lorentzian",
    extrapolate: bool = False,
    pool_cv: Spread | None = None,
    pool_spatial_cv: Spread | None = None,
    pool_length_mm: float | None = None,
    seed: int | None = None,
    measured: Sequence[str] = (),
    table: str = "standard",
) -> TissuePools:
    """The pools of the slice ``maps`` by its labels. ``values`` adds or replaces some, label to
    quantity (as :func:`pool_table` names them) to number. A label of a cell with protons that has no
    value raises. ``extrapolate`` allows fields outside :data:`FIELDS_T`, which the record then says.

    ``pool_cv`` is the coefficient of variation between patients of each ratio and rate, per label, and
    ``pool_spatial_cv`` that of a smooth variation inside a tissue, of length ``pool_length_mm`` (None:
    15): one number for all, label to quantity to number (what is not named does not vary), or
    ``"table"``, the values of :func:`pool_table`. None: none. ``seed`` is the patient's, None that of
    ``maps.record``. See ``pool_spread``; T1 does not follow. The record holds what was drawn.

    ``measured`` names quantities, as ``("bound_ratio",)``, that must not rest on an assumption: a tissue of
    these maps where one does raises. ``record["assumptions"]`` lists them all, by label.

    ``table`` is one of :data:`TABLES`, and in the record."""
    import torch

    from spectramr_io.tissue_maps import Slab

    if isinstance(maps, Slab) or maps.labels.ndim != 2:
        raise ValueError("tissue_pools: needs the maps of one slice")
    solutes, field_t, values = tuple(solutes), float(maps.field_t), values or {}
    check_pools(
        field_t,
        solutes,
        lineshape,
        values,
        extrapolate,
        pool_cv,
        pool_spatial_cv,
        pool_length_mm,
        measured,
        table,
    )
    maps = _by_species(maps)
    outside = not FIELDS_T[0] <= field_t <= FIELDS_T[1]
    wanted = [*BOUND, *(f"{s}_{q}" for s in solutes for q in ("ratio", "rate"))]
    rows = [_row(table, n, values.get(n, {}), wanted) for n in maps.label_names]
    at = maps.labels.long()
    count = torch.bincount(at[maps.pd > 0], minlength=len(rows)).tolist()
    seen = [n for n, c in zip(maps.label_names, count, strict=True) if c]
    if missing := [n for n in seen if rows[maps.label_names.index(n)] is None]:
        raise ValueError(
            f"tissue_pools: no exchange values are known for {missing}; give values= for them"
        )
    if guessed := {n: q for n in seen if (q := assumed(n, measured, values, table))}:
        raise ValueError(
            f"tissue_pools: not measured but assumed: {guessed}; give values= for them, or leave "
            "them out of measured="
        )
    numbers = [r or [0.0] * len(wanted) for r in rows]
    present = sorted({n for n, r in zip(maps.label_names, rows, strict=True) if r is not None})
    held, spread = varied(
        numbers, maps, wanted, pool_cv, pool_spatial_cv, pool_length_mm, seed, present
    )
    record = {
        "simulated": "SIMULATED", "table": table, "solutes": list(solutes), "lineshape": lineshape,
        "values_given": {k: dict(v) for k, v in values.items()}, "labels": present,
        "assumptions": {n: q for n in sorted(seen) if (q := assumed(n, wanted, values, table))},
        "measured": list(measured),
        "field_status": "extrapolated" if outside else "within the range of the values", **spread,
    }  # fmt: skip
    return TissuePools(
        values=held,
        solutes={s: SOLUTES[s] for s in solutes},
        field_t=field_t,
        lineshape=lineshape,
        record=record,
    )
