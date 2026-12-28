"""A lesion with any mask, a real one or a synthetic one, put into any tissue maps.

The result is SIMULATED. The values are the lesion ratios of :func:`patient_twin.tissue_table` (3 T),
used at every field (an assumption away from 3 T). Runs on the device of the maps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

from spectramr_io.blood_products import MAGNETIC
from spectramr_io.measured_maps import table_value
from spectramr_io.tissue_maps import TissueMaps
from spectramr_io.tissue_ops import blur, spacing, stack, tissue_mask

__all__ = [
    "KINDS",
    "insert_lesion",
    "irregular_mask",
    "lesion_ratios",
    "paint",
    "random_site",
    "soften",
]

#: Hours of the acute stroke whose T2 :func:`insert_lesion` uses (an assumption).
ACUTE_HOURS = 4.5


@dataclass(frozen=True)
class _Kind:
    #: Tissue the ratios apply to; ``None`` for the tissue underneath each cell.
    host: str | None
    label: str


KINDS = {
    "ms_lesion": _Kind("white_matter", "ms_lesion"),
    "stroke_acute": _Kind(None, "stroke"),
    "stroke_subacute": _Kind(None, "stroke"),
    "stroke_chronic": _Kind(None, "stroke"),
    "tumour_rim": _Kind("white_matter", "tumour_rim"),
    "tumour_core": _Kind("white_matter", "tumour_core"),
    "oedema": _Kind("white_matter", "oedema"),
    "cartilage_degenerated": _Kind("cartilage", "cartilage_damage"),
    "cartilage_lost": _Kind("fluid", "cartilage_damage"),
    # Blood and calcium; the nuclei that iron marks keep their own tissue and are no lesions.
    **{name: _Kind("white_matter", name) for name, row in MAGNETIC.items() if row.t1 is not None},
}


def lesion_ratios(kind: str) -> dict[str, float]:
    """``t1``, ``t2``, ``pd``, ``adc`` of the lesion over its host."""
    if kind in MAGNETIC:
        return MAGNETIC[kind].ratios()
    if kind == "stroke_acute":
        slope = table_value("white_matter", "t2_acute_slope", 3.0)
        t2 = 1 + slope * ACUTE_HOURS / table_value("white_matter", "t2", 3.0)
        rest = {q: table_value(kind, f"{q}_ratio", 3.0) for q in ("pd", "adc")}
        return {"t1": 1.0, "t2": t2, **rest}
    out = {
        q: (table_value(kind, f"{q}_ratio_low", 3.0) + table_value(kind, f"{q}_ratio_high", 3.0))
        / 2
        for q in ("t1", "t2")
    }
    return out | {q: table_value(kind, f"{q}_ratio", 3.0) for q in ("pd", "adc")}


def irregular_mask(
    maps: Any,
    centre: tuple[int, ...],
    radius_mm: float,
    *,
    seed: int,
    irregularity: float = 0.3,
) -> Any:
    """A SYNTHETIC irregular lesion mask: a disc whose radius carries harmonics 2 to 6 of random
    phase and amplitude. ``centre`` is a cell ``(row, col)``; for a stack or a Slab it is
    ``(layer, row, col)`` and the mask is one body ``(z, y, x)``."""
    import torch

    maps, _ = stack(maps, "irregular_mask")
    if not radius_mm >= 0 or not 0 <= irregularity < 1:
        raise ValueError(f"irregular_mask: radius {radius_mm} mm, irregularity {irregularity}")
    steps = spacing(maps)
    hy, hx = steps[-2:]
    ny, nx = maps.pd.shape[-2:]
    device = maps.pd.device
    y = (torch.arange(ny, device=device) - centre[-2])[:, None] * hy
    x = (torch.arange(nx, device=device) - centre[-1])[None] * hx
    # Drawn on the CPU so that one seed gives one lesion on every device.
    draws = torch.rand(10, generator=torch.Generator().manual_seed(int(seed)), dtype=torch.float64)
    amp, phase = (draws[:5] - 0.5) * 2, draws[5:] * 2 * math.pi
    weight = 1.0 / torch.arange(2, 7, dtype=torch.float64)
    amp = (amp * weight / weight.sum() * irregularity).tolist()
    angle = torch.atan2(y.expand(ny, nx), x.expand(ny, nx))
    radius = torch.full_like(angle, 1.0)
    for k, (a, p) in enumerate(zip(amp, phase.tolist(), strict=True), start=2):
        radius = radius + a * torch.cos(k * angle + p)
    distance = x**2 + y**2
    if maps.pd.ndim == 3:
        z = (torch.arange(maps.pd.shape[0], device=device) - centre[0]) * steps[0]
        distance = distance + z[:, None, None] ** 2
    return distance.sqrt() < radius_mm * radius


def random_site(maps: Any, seed: int, *names: str) -> tuple[int, ...]:
    """One cell ``(row, col)``, or ``(layer, row, col)`` of a stack, of the tissues ``names``."""
    import torch

    maps, _ = stack(maps, "random_site")
    cells = tissue_mask(maps, *names).nonzero()
    if not len(cells):
        raise ValueError(f"the maps have no {' or '.join(names)}")
    g = torch.Generator().manual_seed(int(seed))
    return tuple(cells[int(torch.randint(len(cells), (1,), generator=g))].tolist())


def paint(maps: TissueMaps, alpha: Any, ratios: dict, host: str | None, label: str) -> TissueMaps:
    """``maps`` moved towards ``ratios`` of the host by ``alpha`` in [0, 1], in log space."""
    import torch

    names = maps.label_names
    if label not in names:
        names = (*names, label)
    alpha = torch.where(maps.pd > 0, alpha.clamp(0, 1), 0.0)
    cells = None if host is None else tissue_mask(maps, host)
    if cells is not None and not bool(cells.any()):
        raise ValueError(f"the maps have no {host} to take the lesion values from")

    def blend(value: Any, ratio: float) -> Any:
        base = value if cells is None else value[cells].median()
        target = base * ratio
        ok = (alpha > 0) & (value > 0) & (target > 0)
        mixed = torch.exp(
            (1 - alpha) * value.clamp_min(1e-9).log() + alpha * target.clamp_min(1e-9).log()
        )
        return torch.where(ok, mixed, value).float()

    return replace(
        maps,
        t1_ms=blend(maps.t1_ms, ratios["t1"]),
        t2_ms=blend(maps.t2_ms, ratios["t2"]),
        pd=blend(maps.pd, ratios["pd"]),
        adc=blend(maps.adc, ratios["adc"]) if maps.adc_known else maps.adc,
        labels=torch.where(alpha >= 0.5, names.index(label), maps.labels).to(torch.uint8),
        lesion=torch.maximum(maps.lesion, alpha.float()),
        label_names=names,
    )


def soften(maps: TissueMaps, mask: Any, edge_mm: float) -> Any:
    """``mask`` as float with a Gaussian edge of ``edge_mm``."""
    return blur(mask, [edge_mm / h for h in spacing(maps)])


def insert_lesion(maps: Any, mask: Any, *, kind: str, edge_mm: float = 1.0) -> Any:
    """A lesion of ``kind`` (one of :data:`KINDS`) where ``mask`` is, with a Gaussian edge of
    ``edge_mm`` (0 for none). ``mask`` is bool or in [0, 1] on the maps' grid and device:
    ``(y, x)`` for one slice, ``(z, y, x)`` for a sequence of slices or a Slab, which come back as
    such. Cells with no proton density stay as they are."""
    import torch

    if kind not in KINDS:
        raise ValueError(f"insert_lesion: unknown kind '{kind}'; known {sorted(KINDS)}")
    volume, restore = stack(maps, "insert_lesion")
    if mask.shape != volume.pd.shape or mask.device != volume.pd.device:
        raise ValueError(
            f"insert_lesion: mask {tuple(mask.shape)} on {mask.device} is not on the maps' grid "
            f"{tuple(volume.pd.shape)} on {volume.pd.device}"
        )
    if not edge_mm >= 0:
        raise ValueError(f"insert_lesion: edge_mm must be 0 or more, got {edge_mm}")
    alpha = mask.float()
    if not bool(torch.isfinite(alpha).all()) or bool(((alpha < 0) | (alpha > 1)).any()):
        raise ValueError("insert_lesion: mask values must be in [0, 1]")
    row = KINDS[kind]
    out = paint(volume, soften(volume, alpha, edge_mm), lesion_ratios(kind), row.host, row.label)
    entry = {"kind": kind, "edge_mm": float(edge_mm), "values": "3 T ratios", "simulated": True}
    return restore(out, lambda r: {**r, "inserted": [*r.get("inserted", []), entry]})
