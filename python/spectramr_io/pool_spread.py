r"""How exchanging pools differ between patients and within one tissue. SIMULATED.

A quantity of :mod:`tissue_pools` is multiplied by ``1 + cv z``, as the patient twin does for T1, T2, PD
and ADC with ``tissue_cv``: once with one ``z`` per patient, label and quantity (``pool_cv``), once with a
smooth ``z`` over the patient, one field per quantity shared by its tissues (``pool_spatial_cv``). ``z`` is
a normal clipped at two deviations and scaled so that its own deviation is 1 again, so a ``cv`` is the
spread that comes out. The field is the ``correlated_noise`` of ``heterogeneous_growth``.

All draws are **independent of T1** and of each other. In brain R1 rises with the bound ratio: over
three tissues of 11 people ``R1 = 0.31 + 4.47 ratio`` (doi:10.1109/TMI.2021.3088258). The table's means
hold most of that, being means of tissues; what varies about them here does not follow it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from spectramr_io import _native
from spectramr_io.heterogeneous_growth import LATTICE_MM, correlated_noise
from spectramr_io.scanner_fields import positions

__all__ = [
    "LENGTH_MM",
    "Spread",
    "check_spread",
    "fields_at",
    "patient_factors",
    "spread_rows",
    "varied",
]

#: Either spread as a caller gives it: one number, by label and quantity, or ``"table"``.
Spread = float | str | Mapping[str, Mapping[str, float]]

_CLIP = 2.0
_INSIDE = math.erf(_CLIP / math.sqrt(2.0))
#: Standard deviation of a normal clipped at ``_CLIP``.
_CLIPPED_SD = math.sqrt(
    _INSIDE
    - 2.0 * _CLIP * math.exp(-0.5 * _CLIP**2) / math.sqrt(2.0 * math.pi)
    + _CLIP**2 * (1.0 - _INSIDE)
)
#: The lowest share of its table value a quantity may fall to at the extremes of both draws.
_LEAST = 0.1

#: Deviation of the Gaussian that smooths the field, mm; the correlation is 1/e at twice that.
LENGTH_MM = 15.0
_LENGTHS_MM = (5.0, 60.0)
#: The field is drawn over this square about the isocentre, whatever the field of view.
_EXTENT_MM = 400.0
#: Cells of the lattice per length: linear interpolation then takes 0.5 % off the deviation.
_CELLS = 4

_MPF = "between 11 people, macromolecular proton fraction {} %: Yarnykh 2021, doi:10.1109/TMI.2021.3088258"
_DEEP = (
    "Hou et al. 2024, doi:10.1038/s41598-024-67445-4: deviations between 17 people of 0.41, 0.58, 0.50 and "
    "0.83 in 6.00, 5.53, 5.79 and 6.02 %, their mean; that of repeats is not taken off"
)
_AMIDE = "between-subject CV of an amide contrast at 3 T, {}, less its repeat CV; that it is all of the ratio is assumed: Cronin et al. 2024, doi:10.1038/s41598-024-75777-4"
_NOE = _AMIDE.replace("an amide", "an Overhauser")
_REPEATS = "not known: regions and people together spread by 0.11 (ratio) and 0.18 (rate) in white matter, no more than repeated scans do, in Dortch et al. 2011, doi:10.1002/mrm.22928"

_Row = tuple[float, str, str]
_GREY = ("cortical_grey", "deep_grey")
_LESIONS = (
    "ms_lesion", "ms_enhancing", "stroke", "tumour_rim", "tumour_core", "oedema", "cartilage_damage",
    "infarct", "infarct_oedema", "liver_lesion", "fatty_liver", "prostate_cancer",
)  # fmt: skip


def _of(sd: float, percent: float, who: str) -> _Row:
    """The spread of ``f / (1 - f)`` from the mean and deviation in percent of the bound fraction ``f``."""
    return sd / percent / (1 - percent / 100), "derived", f"{who}, fraction {percent} ({sd}) %"


#: Outside the brain: of the bound ratio, repeats of a scan included where the paper does not separate them.
_ORGANS = {
    "cartilage": _of(0.89, 12.46, "between 20 people: doi:10.1016/j.joca.2014.06.004"),
    "meniscus": _of(2.3, 11.45, "between 20 people: doi:10.3390/s22197459"),
    "muscle": _of(1.0, 8.0, "between 10 people: doi:10.1002/mrm.22562"),
    "liver": _of(0.26, 5.94, "between 10 people without fibrosis: doi:10.1002/nbm.3437"),
    "renal_cortex": _of(0.9, 6.4, "between 10 pigs: doi:10.1097/RLI.0000000000000843"),
    "renal_medulla": _of(1.1, 4.7, "between 10 pigs: doi:10.1097/RLI.0000000000000843"),
    "myocardium": (0.65 / 4.30, "derived", "between 10 people, ratio 4.30 (0.65) %: doi:10.1002/mrm.28577"),
    **dict.fromkeys(
        ("spleen", "blood", "lung", "bowel", "prostate_peripheral", "prostate_transition"),
        (0.1, "assumption", "not known"),
    ),
}  # fmt: skip
_TISSUES = (*_GREY, "white_matter", "cerebellum_brainstem", *_LESIONS, *_ORGANS)
_SOLUTES = ("amide", "guanidinium", "amine", "hydroxyl", "phosphocreatine", "noe")
#: What varies; T2 and the positions of the lines do not.
QUANTITIES = tuple(f"{p}_{q}" for p in ("bound", *_SOLUTES) for q in ("ratio", "rate"))


def _between(label: str) -> dict[str, _Row]:
    guess = "assumption"
    if label in _LESIONS:
        out = dict.fromkeys(QUANTITIES, (0.1, guess, "not known"))
        return out | {"bound_ratio": (0.2, guess, "not known; lesions differ more than tissue")}
    out = dict.fromkeys(QUANTITIES, (0.1, guess, "not known"))
    if label in _ORGANS:
        return out | {"bound_ratio": _ORGANS[label]}
    out["bound_rate"] = (0.1, guess, _REPEATS)
    # Relative spread of the ratio f / (1 - f) from that of the fraction f: over (1 - f).
    white = (0.34 / 12.34 / (1 - 0.1234), "derived", _MPF.format("12.34 (0.34)"))
    grey = (0.11 / 6.33 / (1 - 0.0633), "derived", _MPF.format("6.33 (0.11)"))
    if label == "white_matter":
        amide, noe = (12.6, 4.2), (3.4, 2.0)
        out["bound_ratio"] = white
    else:
        amide, noe = (15.2, 6.2), (4.2, 1.6)
        out["bound_ratio"] = {
            "cortical_grey": grey,
            "deep_grey": (0.58 / 5.84 / (1 - 0.0584), "derived", _DEEP),
        }.get(label, (white[0], guess, "as white matter"))
    for name, (all_of_it, repeat), ref in (("amide", amide, _AMIDE), ("noe", noe, _NOE)):
        value = math.sqrt(all_of_it**2 - repeat**2) / 100
        out[f"{name}_ratio"] = (value, guess, ref.format(f"{all_of_it} %"))
    return out


def _within(label: str) -> dict[str, _Row]:
    if label in _LESIONS:
        return dict.fromkeys(QUANTITIES, (0.1, "assumption", "not known"))
    return dict.fromkeys(QUANTITIES, (0.05, "assumption", _REPEATS))


_TABLE = {
    "pool_cv": {n: _between(n) for n in _TISSUES},
    "pool_spatial_cv": {n: _within(n) for n in _TISSUES},
}


def spread_rows() -> list[dict]:
    """The values of ``"table"`` as rows of ``pool_table``: ``<quantity>_cv``, ``<quantity>_spatial_cv``."""
    rows = [
        {"name": n, "quantity": q + kind.removeprefix("pool"), "value": v, "unit": "1",
         "status": s, "reference": r}
        for kind, table in _TABLE.items()
        for n, row in table.items()
        for q, (v, s, r) in row.items()
    ]  # fmt: skip
    length = {"name": "all", "quantity": "spatial_length", "value": LENGTH_MM, "unit": "mm"}
    return [*rows, {**length, "status": "assumption", "reference": "not known"}]


def _cv(kind: str, asked: Spread | None, label: str, quantity: str) -> float:
    if asked is None or quantity not in QUANTITIES:
        return 0.0
    if isinstance(asked, str):
        row = _TABLE[kind].get(label, {})
        return row[quantity][0] if quantity in row else 0.0
    if isinstance(asked, Mapping):
        return float(asked.get(label, {}).get(quantity, 0.0))
    return float(asked)


def cv_of(kind: str, asked: Spread | None, labels: Sequence[str], wanted: Sequence[str]) -> list:
    """The spread ``[label][quantity]`` of ``asked``, the ``pool_cv`` or ``pool_spatial_cv`` (``kind``)."""
    return [[_cv(kind, asked, n, q) for q in wanted] for n in labels]


def check_spread(
    pool_cv: Spread | None = None,
    pool_spatial_cv: Spread | None = None,
    pool_length_mm: float | None = None,
) -> None:
    """Raise what ``tissue_pools`` refuses of the three. It does not depend on what is drawn."""
    labels = _native.patient_labels()
    for kind, asked in (("pool_cv", pool_cv), ("pool_spatial_cv", pool_spatial_cv)):
        if asked is None:
            continue
        if isinstance(asked, str):
            if asked != "table":
                raise ValueError(f"{kind}: unknown spread {asked!r}; known: ['table']")
        elif isinstance(asked, Mapping):
            if wrong := sorted(set(asked) - set(labels)):
                raise ValueError(f"{kind}: unknown labels {wrong}")
            named = {q for row in asked.values() for q in row}
            if wrong := sorted(named - set(QUANTITIES)):
                raise ValueError(
                    f"{kind}: {wrong} do not vary or are unknown; known: {list(QUANTITIES)}"
                )
        elif isinstance(asked, bool) or not isinstance(asked, (int, float)):
            raise TypeError(f"{kind} is a number, 'table' or label to quantity, got {asked!r}")
        table = [v for row in cv_of(kind, asked, labels, QUANTITIES) for v in row]
        if not all(math.isfinite(v) and v >= 0 for v in table):
            raise ValueError(f"{kind} must be finite and at least 0, got {asked!r}")
    if pool_length_mm is not None:
        if pool_spatial_cv is None:
            raise ValueError("pool_length_mm is the length of pool_spatial_cv, which is not given")
        low, high = _LENGTHS_MM
        if not low <= pool_length_mm <= high:
            raise ValueError(f"pool_length_mm must be in [{low}, {high}], got {pool_length_mm!r}")
    reach = _CLIP / _CLIPPED_SD
    for n in labels:
        for q in QUANTITIES:
            a, b = (
                _cv("pool_cv", pool_cv, n, q),
                _cv("pool_spatial_cv", pool_spatial_cv, n, q),
            )
            if min(1 - reach * a, 1 - reach * b, (1 - reach * a) * (1 - reach * b)) < _LEAST:
                raise ValueError(
                    f"pool_cv {a:g} and pool_spatial_cv {b:g} let {q} of {n} fall below {_LEAST:g} "
                    "of its value, too near zero"
                )


def _normal(seed: int, scope: list) -> float:
    import torch

    g = torch.Generator().manual_seed(_native.derive_seed(seed, "tissue_pools", scope))
    return float(torch.randn((), generator=g, dtype=torch.float64))


def patient_factors(
    asked: Spread | None, labels: Sequence[str], wanted: Sequence[str], seed: int
) -> list[list[float]]:
    """``[label][quantity]``: what this patient has of the table's value. A draw depends on the seed,
    the label and the quantity alone, not on the slice or on what else is asked for."""

    def factor(label: str, quantity: str, cv: float) -> float:
        if cv == 0.0:
            return 1.0
        z = _normal(seed, ["patient", label, quantity])
        return 1.0 + cv * min(max(z, -_CLIP), _CLIP) / _CLIPPED_SD

    table = cv_of("pool_cv", asked, labels, wanted)
    return [
        [factor(n, q, cv) for q, cv in zip(wanted, row, strict=True)]
        for n, row in zip(labels, table, strict=True)
    ]


def fields_at(maps: Any, quantities: Sequence[str], length_mm: float, seed: int) -> Any:
    """``(quantity, h, w)`` float32: the smooth clipped field of unit deviation of each quantity on the
    cells of ``maps``. It is one field in 3-D: slices of a patient cut it at their height, and neither
    the matrix nor the field of view changes it. Drawn on the host, interpolated on the maps' device."""
    import torch

    if max(maps.fov_mm) > _EXTENT_MM:
        raise ValueError(
            f"pool_spatial_cv is drawn over {_EXTENT_MM:g} mm, less than the field of view {maps.fov_mm}"
        )
    z = float(maps.record.get("slice_z_mm", 0.0)) / length_mm
    # Through the slices the same Gaussian, over layers of noise one deviation apart.
    layers = range(math.floor(z) - 3, math.floor(z) + 5)
    weights = [math.exp(-0.5 * (z - k) ** 2) for k in layers]
    norm = math.sqrt(sum(w * w for w in weights))
    # ``correlated_noise`` counts in cells of ``LATTICE_MM``; here a cell is ``length_mm / _CELLS``.
    half = math.ceil(0.5 * _EXTENT_MM * _CELLS / length_mm)
    n, reach = 2 * half + 1, half * length_mm / _CELLS
    fields = []
    for q in quantities:
        total = torch.zeros(n, n)
        for k, w in zip(layers, weights, strict=True):
            of = _native.derive_seed(seed, "tissue_pools", ["field", q, k])
            g = torch.Generator().manual_seed(of)
            total += w / norm * correlated_noise(1, (n, n), _CELLS * LATTICE_MM, g)[0]
        fields.append(total)
    lattice = torch.stack(fields).to(maps.pd.device)
    matrix = tuple(c // maps.oversample for c in maps.pd.shape)
    x, y, _ = positions(tuple(maps.pd.shape), matrix, maps.fov_mm, device=maps.pd.device) / reach
    out = torch.nn.functional.grid_sample(
        lattice[None], torch.stack((x, y), -1)[None].float(), mode="bilinear", align_corners=True,
        padding_mode="border",
    )[0]  # fmt: skip
    return out.clamp(-_CLIP, _CLIP) / _CLIPPED_SD


def _patient_seed(maps: Any, seed: int | None) -> int:
    if seed is None:
        if (seed := maps.record.get("seed")) is None:
            raise ValueError(
                "tissue_pools: these maps hold no patient seed; give seed= to vary them"
            )
        seed = int(seed) % 2**64  # the record holds it signed
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**64:
        raise ValueError(f"tissue_pools: seed must be an int in [0, 2**64), got {seed!r}")
    return seed


def _plain(asked: Spread | None) -> Any:
    return {n: dict(r) for n, r in asked.items()} if isinstance(asked, Mapping) else asked


def varied(
    table: list[list[float]], maps: Any, wanted: Sequence[str], pool_cv: Spread | None,
    pool_spatial_cv: Spread | None, pool_length_mm: float | None, seed: int | None,
    known: Sequence[str],
) -> tuple[Any, dict]:  # fmt: skip
    """``table`` ``[label][quantity]`` on the cells of ``maps``, ``(quantity, h, w)`` float32, with the
    spreads of :func:`check_spread`, and what to record of them for the labels ``known``."""
    import torch

    at, names = maps.labels.long(), maps.label_names
    spread = {}
    if pool_cv is not None or pool_spatial_cv is not None:
        seed = _patient_seed(maps, seed)
        factors = patient_factors(pool_cv, names, wanted, seed)
        table = [
            [v * f for v, f in zip(*pair, strict=True)] for pair in zip(table, factors, strict=True)
        ]
        length = LENGTH_MM if pool_length_mm is None else float(pool_length_mm)
        spread["spread"] = {
            "seed": seed, "pool_cv": _plain(pool_cv), "pool_spatial_cv": _plain(pool_spatial_cv),
            "pool_length_mm": None if pool_spatial_cv is None else length,
            "relation_to_t1": "independent",
            "patient_values": {
                n: dict(zip(wanted, v, strict=True))
                for n, v in zip(names, table, strict=True) if n in known
            },
        }  # fmt: skip
    held = torch.tensor(table, dtype=torch.float32, device=at.device)[at].movedim(-1, 0)
    if pool_spatial_cv is not None:
        cv = torch.tensor(cv_of("pool_spatial_cv", pool_spatial_cv, names, wanted))
        moving = [i for i in range(len(wanted)) if bool(cv[:, i].any())]
        if moving:
            size = cv[:, moving].to(at.device)[at].movedim(-1, 0)
            held = held.clone()
            held[moving] *= 1.0 + size * fields_at(maps, [wanted[i] for i in moving], length, seed)
    return held.contiguous(), spread
