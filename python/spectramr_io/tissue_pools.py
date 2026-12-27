r"""The protons of tissue that exchange with its water: a bound (macromolecular) pool and dissolved
amide, guanidinium, amine and relayed-Overhauser pools, which ``saturation_scan`` saturates.

:func:`tissue_pools` gives them as maps, one value per label of :class:`TissueMaps`. A pool is its
**ratio**, protons of the pool per proton of water, its **rate** to water in 1/s, its T1 and T2,
and its place in ppm from water, positive downfield. The rate from water to the pool is the ratio times
that. The bound fraction of the literature is ``ratio / (1 + ratio)``.

Every value is listed by :func:`pool_table` with its status: ``source``, ``derived`` or
``assumption``. A label without values is refused by name, never filled in. ``pool_spread`` lets them
differ between patients and within a tissue. SIMULATED data.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from spectramr_io import _native
from spectramr_io.pool_spread import Spread, check_spread, spread_rows, varied

__all__ = [
    "FIELDS_T",
    "SOLUTES",
    "Solute",
    "TissuePools",
    "check_pools",
    "pool_table",
    "tissue_pools",
]

_STANISZ = "Stanisz et al. 2005, doi:10.1002/mrm.20605, in vitro, as the pulseq-cest library has it"
_VANZIJL = "van Zijl et al. 2018, doi:10.1016/j.neuroimage.2017.04.045, Table 1"
_HUA = "Hua et al. 2007, doi:10.1002/mrm.21387: 2.34 (0.17) ppm upfield, white matter at 3 T"
_GLIOMA = (
    "Tozer et al. 2011, doi:10.1002/nbm.1614: bound fraction 6.0 % to 1.7 %, seven gliomas of grade "
    "II and one of grade III"
)
_AROUND = "as the 2.2 % of normal-appearing peritumoral tissue in Tozer et al. 2011"
_CHRONIC = "size assumed; lower in lesions: Davies et al. 2004, doi:10.1191/1352458504ms1105oa"
_ACUTE = "size assumed; most abnormal when enhancing: Levesque et al. 2010, doi:10.1002/mrm.22244"
_RAT = "rat 9L tumour at 9.4 T, fitted fraction {}: doi:10.1002/mrm.29675, Table 1"
_ACID = "pH fall of 0.4 assumed, rate as 10^pH; slower in ischaemia: Zhou et al. 2003, doi:10.1038/nm907"

#: Protons of pure water, mM.
_WATER_MM = 111e3
#: Fields the values are used at, T. The bound pool's were alike at 1.5 and 3 T (Stanisz 2005), and
#: van Zijl 2018 keeps one set from 1.5 to 7 T and above; positions are in ppm at any field.
FIELDS_T = (1.5, 7.0)


@dataclass(frozen=True)
class Solute:
    """The line of a dissolved pool: ``ppm`` from water, positive downfield; T1 and T2 in ms. A pool of
    several ``lines`` shares its protons equally among them, and ``ppm`` is their mean."""

    ppm: float
    t1_ms: float
    t2_ms: float
    lines: tuple[float, ...] = ()

    @property
    def positions(self) -> tuple[float, ...]:
        return self.lines or (self.ppm,)


#: Positions and T2 of van Zijl 2018, Table 1. The T1 of 1.3 s is an assumption, that of the pulseq-cest library.
SOLUTES = {
    "amide": Solute(3.5, 1300.0, 100.0),
    "guanidinium": Solute(2.0, 1300.0, 170.0),
    "amine": Solute(3.0, 1300.0, 200.0),
    "noe": Solute(-2.75, 1300.0, 5.0, (-1.75, -2.25, -2.75, -3.25, -3.75)),
}
#: Protons in mM (of all lines) and rate in 1/s of grey matter.
_IN_GREY = {
    "amide": (72.0, 30.0),
    "guanidinium": (20.0, 1100.0),
    "amine": (20.0, 5500.0),
    "noe": (500.0, 16.0),
}

_Value = tuple[float, str, str]
#: What ``tissue_pools`` takes unless told otherwise.
DEFAULT_SOLUTES = ("amide", "guanidinium", "noe")
LINESHAPES = ("super_lorentzian", "gaussian", "lorentzian")
_BOUND = ("bound_ratio", "bound_rate", "bound_t2_us", "bound_ppm")


def _bound(ratio: float, rate: float, t2_us: float, ref: str) -> dict[str, _Value]:
    values = zip(_BOUND, (ratio, rate, t2_us), strict=False)
    shift = {"bound_ppm": (-2.34, "assumption", "as white matter")}
    return {n: (v, "source", ref) for n, v in values} | shift


def _solutes(status: str, ref: str) -> dict[str, _Value]:
    out = {}
    for name, (mm, rate) in _IN_GREY.items():
        out[f"{name}_ratio"] = (mm / _WATER_MM, status, ref)
        out[f"{name}_rate"] = (rate, status, ref)
    return out


def _scaled(row: dict[str, _Value], name: str, by: float, status: str, ref: str) -> dict:
    return {**row, name: (row[name][0] * by, status, ref)}


def _table() -> dict[str, dict[str, _Value]]:
    guess = "assumption"
    grey = _bound(5.5e3 / _WATER_MM, 40.0, 9.0, _VANZIJL) | _solutes("source", _VANZIJL)
    white = _bound(0.139, 23.0, 10.0, _STANISZ) | _solutes(guess, "as grey matter")
    white["bound_ppm"] = (-2.34, "source", _HUA)
    mean = {
        n: ((v[0] + white[n][0]) / 2, guess, "mean of grey and white matter")
        for n, v in grey.items()
    }
    none = dict.fromkeys(grey, (0.0, guess, "no exchanging pool"))
    none["bound_t2_us"] = (10.0, guess, "unused: the pool is empty")
    lesion = {n: (v[0], guess, "as white matter") for n, v in white.items()}
    # Fractions to ratios: f / (1 - f).
    solid = (0.017 / 0.983) / (0.060 / 0.940)
    around = (0.022 / 0.978) / (0.060 / 0.940)
    tumour = _scaled(lesion, "bound_ratio", solid, "derived", _GLIOMA)
    tumour = _scaled(tumour, "amide_ratio", 0.13 / 0.10, "derived", _RAT.format("0.13 to 0.10 %"))
    tumour = _scaled(tumour, "noe_ratio", 0.95 / 1.53, "derived", _RAT.format("0.95 to 1.53 %"))
    return {
        "cortical_grey": grey,
        "deep_grey": {n: (v[0], guess, "as cortical grey") for n, v in grey.items()},
        "white_matter": white,
        "cerebellum_brainstem": mean,
        "csf": none,
        "ventricle": none,
        "fat": none,
        "ms_lesion": _scaled(lesion, "bound_ratio", 0.65, guess, _CHRONIC),
        "ms_enhancing": _scaled(lesion, "bound_ratio", 0.4, guess, _ACUTE),
        "stroke": _scaled(mean, "amide_rate", 10**-0.4, guess, _ACID),
        "tumour_rim": tumour,
        "tumour_core": tumour,
        "oedema": _scaled(lesion, "bound_ratio", around, guess, _AROUND),
    }


_POOLS = _table()


def pool_table() -> list[dict]:
    """Every value: ``name``, ``quantity``, ``value``, ``unit``, ``status``, ``reference``; after them the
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
        for n, row in _POOLS.items()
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


def _row(name: str, given: Mapping[str, float], wanted: Sequence[str]) -> list[float] | None:
    """The values of label ``name`` with the caller's in front, or None where one is unknown."""
    known = {q: v[0] for q, v in _POOLS.get(name, {}).items()} | dict(given)
    if any(q not in known for q in wanted):
        return None
    return [float(known[q]) for q in wanted]


def _check_lineshape(name: str) -> None:
    if name not in LINESHAPES:
        raise ValueError(f"unknown lineshape {name!r}; known: {list(LINESHAPES)}")


def known_labels(values: Mapping[str, Mapping[str, float]] | None = None) -> set[str]:
    """The labels with values of their own or in ``values``."""
    return set(_POOLS) | set(values or {})


def check_pools(
    field_t: float,
    solutes: Sequence[str] = DEFAULT_SOLUTES,
    lineshape: str = "super_lorentzian",
    values: Mapping[str, Mapping[str, float]] | None = None,
    extrapolate: bool = False,
    pool_cv: Spread | None = None,
    pool_spatial_cv: Spread | None = None,
    pool_length_mm: float | None = None,
) -> None:
    """Raise what :func:`tissue_pools` refuses before it looks at a patient."""
    _check_lineshape(lineshape)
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
    every = {q for row in _POOLS.values() for q in row}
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
) -> TissuePools:
    """The pools of the slice ``maps`` by its labels. ``values`` adds or replaces some, label to
    quantity (as :func:`pool_table` names them) to number. A label of a cell with protons that has no
    value raises. ``extrapolate`` allows fields outside :data:`FIELDS_T`, which the record then says.

    ``pool_cv`` is the coefficient of variation between patients of each ratio and rate, per label, and
    ``pool_spatial_cv`` that of a smooth variation inside a tissue, of length ``pool_length_mm`` (None:
    15): one number for all, label to quantity to number (what is not named does not vary), or
    ``"table"``, the values of :func:`pool_table`. None: none. ``seed`` is the patient's, None that of
    ``maps.record``. See ``pool_spread``; T1 does not follow. The record holds what was drawn."""
    import torch

    from spectramr_io.tissue_maps import Slab

    if isinstance(maps, Slab) or maps.labels.ndim != 2:
        raise ValueError("tissue_pools: needs the maps of one slice")
    solutes, field_t, values = tuple(solutes), float(maps.field_t), values or {}
    check_pools(
        field_t, solutes, lineshape, values, extrapolate, pool_cv, pool_spatial_cv, pool_length_mm
    )
    outside = not FIELDS_T[0] <= field_t <= FIELDS_T[1]
    wanted = [*_BOUND, *(f"{s}_{q}" for s in solutes for q in ("ratio", "rate"))]
    rows = [_row(n, values.get(n, {}), wanted) for n in maps.label_names]
    lacking = torch.tensor([r is None for r in rows], device=maps.labels.device)
    at = maps.labels.long()
    count = torch.bincount(at[(maps.pd > 0) & lacking[at]], minlength=len(rows)).tolist()
    if missing := [n for n, c in zip(maps.label_names, count, strict=True) if c]:
        raise ValueError(
            f"tissue_pools: no exchange values are known for {missing}; give values= for them"
        )
    table = [r or [0.0] * len(wanted) for r in rows]
    present = sorted({n for n, r in zip(maps.label_names, rows, strict=True) if r is not None})
    held, spread = varied(
        table, maps, wanted, pool_cv, pool_spatial_cv, pool_length_mm, seed, present
    )
    record = {
        "simulated": "SIMULATED", "solutes": list(solutes), "lineshape": lineshape,
        "values_given": {k: dict(v) for k, v in values.items()}, "labels": present,
        "field_status": "extrapolated" if outside else "within the range of the values", **spread,
    }  # fmt: skip
    return TissuePools(
        values=held,
        solutes={s: SOLUTES[s] for s in solutes},
        field_t=field_t,
        lineshape=lineshape,
        record=record,
    )
