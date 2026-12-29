"""Reversible dephasing R2' of brain tissue in a functional series.

:func:`t2_prime_map` gives the ``t2_prime_ms`` of ``scanner_twin.play``. ``"published"`` takes the rates of
``tissue_dephasing`` for :data:`MEASURED`; the others, lesions among them, keep the ASSUMPTIONS of
``R2_PRIME_3T``. Maps from ``with_r2_prime`` bring the rates of every tissue, and its rules for lesions.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from spectramr_io.blood_products import MAGNETIC
from spectramr_io.functional_values import FIELDS_T
from spectramr_io.tissue_dephasing import OTHER_3T, R2_PRIME_3T, tissue_rates
from spectramr_io.tissue_maps import NONE_MS, t2_prime_of
from spectramr_io.tissue_ops import tissue_mask, with_nuclei

__all__ = [
    "OTHER_3T", "R2_PRIME_3T", "check_r2_prime", "chosen_t2_prime", "published_record", "t2_prime_map",
]  # fmt: skip

#: The tissues whose T2* was measured from 0.5 to 7 T.
MEASURED = ("cortical_grey", "deep_grey", "white_matter")


def _measured(name: str, says: dict) -> bool:
    return name in MEASURED and "value" in says


def t2_prime_map(maps: Any, *, table: Mapping[str, float] | str | None = None) -> Any:
    """``t2_prime_ms`` float32 on the object grid of ``maps``. R2' is that of ``table`` (1/s at
    3 T, :data:`R2_PRIME_3T` without one) times ``maps.field_t / 3``: linear in the field, an
    ASSUMPTION. ``table="published"`` takes ``tissue_dephasing.tissue_rates`` for :data:`MEASURED` and
    for blood, calcium and named nuclei, and the default for the others."""
    import torch

    if isinstance(table, str) and table != "published":
        raise ValueError(f"t2_prime_map: table is a mapping or 'published', got {table!r}")
    scale = float(maps.field_t) / 3.0
    if table == "published":
        rates, note = tissue_rates([maps], "published")
        known = {n: rates[n] / scale for n in note if n in MAGNETIC or _measured(n, note[n])}
        table = {**R2_PRIME_3T, **known}
    if table is None:
        own = with_nuclei(R2_PRIME_3T)
        table = {n: v for n, v in own.items() if n in R2_PRIME_3T or n in maps.label_names}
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
    """The ``t2_prime_ms`` of a checked ``r2_prime``, None for False. Maps that have an ``r2_prime`` of
    their own (``with_r2_prime``) keep it, and refuse another choice than the default."""
    if getattr(maps, "r2_prime", None) is not None:
        if r2_prime != "published":
            raise ValueError(f"r2_prime={r2_prime!r}: the maps have one already (with_r2_prime)")
        return t2_prime_of(maps, None)
    if r2_prime is False:
        return None
    return t2_prime_map(maps, table=None if r2_prime == "assumed" else r2_prime)


def published_record(maps: Sequence[Any]) -> list[dict]:
    """What the R2' of each slice rests on, by tissue, 1/s at the field."""
    own = [m.record.get("r2_prime") for m in maps]
    return [
        {
            n: v
            for n, v in tissue_rates([m], "published")[1].items()
            if n in MAGNETIC or _measured(n, v)
        }
        if given is None
        else given["tissues"]
        for m, given in zip(maps, own, strict=True)
    ]
