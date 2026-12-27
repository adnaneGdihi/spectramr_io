"""Reversible dephasing R2' of brain tissue, for a gradient-echo or echo-planar readout.

``TissueMaps`` holds T2 and no R2', so without it a played gradient echo decays with T2 and the
intravoxel field spread alone. :func:`t2_prime_map` gives the ``t2_prime_ms`` of
``scanner_twin.play``; a play that is not given one is unchanged. The rates of :data:`R2_PRIME_3T` are
ASSUMPTIONS; ``"published"`` takes the measured T2* of ``functional_values`` instead.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

from spectramr_io.functional_values import FIELDS_T, Value, value
from spectramr_io.tissue_ops import tissue_mask

__all__ = [
    "R2_PRIME_3T", "check_r2_prime", "chosen_t2_prime", "published_r2_prime", "published_record",
    "t2_prime_map",
]  # fmt: skip

#: R2' in 1/s at 3 T; a tissue not listed has :data:`OTHER_3T`. Assumptions.
R2_PRIME_3T = {
    "cortical_grey": 4.0,
    "deep_grey": 7.0,
    "cerebellum_brainstem": 4.0,
    "white_matter": 3.0,
    "csf": 0.2,
}
OTHER_3T = 3.0
#: T2' of a cell without reversible dephasing, ms: ``play`` wants a positive number everywhere.
NONE_MS = 1e12


def published_r2_prime(maps: Any) -> dict[str, tuple[float, Value]]:
    """``{tissue: (R2' in 1/s at the field of the maps, its T2*)}`` of the tissues whose T2* was
    measured: ``1 / T2*`` less one over the median T2 of the tissue in ``maps``, at least 0."""
    import torch

    names = ("cortical_grey", "deep_grey", "white_matter")
    out = {}
    for name in names:
        star = value(f"t2_star_{name}", float(maps.field_t))
        cells = maps.t2_ms[tissue_mask(maps, name)]
        if len(cells):
            t2 = float(torch.median(cells))
            out[name] = (max(0.0, 1e3 / star.value - 1e3 / t2), star)
    return out


def t2_prime_map(maps: Any, *, table: Mapping[str, float] | str | None = None) -> Any:
    """``t2_prime_ms`` float32 on the object grid of ``maps``. R2' is that of ``table`` (1/s at
    3 T, :data:`R2_PRIME_3T` without one) times ``maps.field_t / 3``: linear in the field, an
    ASSUMPTION. ``table="published"`` takes :func:`published_r2_prime`, and the default for the tissues
    without a measurement."""
    import torch

    if isinstance(table, str) and table != "published":
        raise ValueError(f"t2_prime_map: table is a mapping or 'published', got {table!r}")
    scale = float(maps.field_t) / 3.0
    if table == "published":
        known = {n: rate / scale for n, (rate, _) in published_r2_prime(maps).items()}
        table = {**R2_PRIME_3T, **known}
    table = R2_PRIME_3T if table is None else table
    if unknown := sorted(set(table) - set(maps.label_names)):
        raise ValueError(f"t2_prime_map: unknown tissues {unknown}; known: {maps.label_names}")
    if not all(math.isfinite(v) and v >= 0 for v in table.values()):
        raise ValueError("t2_prime_map: every R2' must be finite and at least 0")
    rate = torch.full_like(maps.pd, OTHER_3T)
    for name, size in table.items():
        rate = torch.where(tissue_mask(maps, name), float(size), rate)
    rate = rate * scale
    return torch.where(rate > 0, 1000.0 / rate.clamp_min(1e-9), NONE_MS)


def check_r2_prime(r2_prime: Any, field_t: float) -> None:
    """Raises unless ``r2_prime`` is ``"published"``, ``"assumed"`` or False and holds at the field."""
    if r2_prime is not False and r2_prime not in ("published", "assumed"):
        raise ValueError(f"r2_prime is 'published', 'assumed' or False, got {r2_prime!r}")
    if r2_prime == "published" and not FIELDS_T[0] <= field_t <= FIELDS_T[1]:
        raise ValueError(
            f"r2_prime='published': no T2* was measured at {field_t} T, only from {FIELDS_T[0]} to "
            f"{FIELDS_T[1]} T; 'assumed' takes R2' in proportion to the field"
        )


def chosen_t2_prime(maps: Any, r2_prime: Any) -> Any:
    """The ``t2_prime_ms`` of a checked ``r2_prime``, None for False."""
    if r2_prime is False:
        return None
    return t2_prime_map(maps, table=None if r2_prime == "assumed" else r2_prime)


def published_record(maps: Sequence[Any]) -> list[dict]:
    """The R2' of each slice, 1/s at the field, with the T2* it follows from."""
    return [
        {n: {"r2_prime_per_s": rate, "t2_star": asdict(v)} for n, (rate, v) in found.items()}
        for found in map(published_r2_prime, maps)
    ]
