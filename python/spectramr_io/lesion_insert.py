"""A lesion with any mask, a real one or a synthetic one, put into any tissue maps.

The result is SIMULATED. The values are the lesion ratios of :func:`patient_twin.tissue_table` (3 T),
used at every field (an assumption away from 3 T). Runs on the device of the maps.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from spectramr_io.measured_maps import table_value
from spectramr_io.tissue_maps import Slab, TissueMaps

__all__ = ["KINDS", "insert_lesion", "irregular_mask", "random_site", "tissue_mask"]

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
}


def _ratios(kind: str) -> dict[str, float]:
    """``t1``, ``t2``, ``pd``, ``adc`` of the lesion over its host."""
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


def tissue_mask(maps: TissueMaps, *names: str) -> Any:
    """Bool cells whose label is one of ``names``."""
    mask = maps.labels != maps.labels
    for i, name in enumerate(maps.label_names):
        if name in names:
            mask = mask | (maps.labels == i)
    return mask


def _cell_mm(maps: TissueMaps) -> tuple[float, float]:
    ny, nx = maps.pd.shape
    return maps.fov_mm[0] / ny, maps.fov_mm[1] / nx


def _blur(mask: Any, sigma: tuple[float, float]) -> Any:
    """Gaussian of ``sigma`` cells ``(y, x)``, zero outside the grid."""
    import torch

    out = mask.float()[None, None]
    for axis, s in enumerate(sigma):
        if s <= 0:
            continue
        r = max(1, math.ceil(3 * s))
        x = torch.arange(-r, r + 1, device=out.device, dtype=out.dtype)
        k = torch.exp(-(x**2) / (2 * s**2))
        k = k / k.sum()
        shape, pad = ((1, 1, -1, 1), (r, 0)) if axis == 0 else ((1, 1, 1, -1), (0, r))
        out = torch.nn.functional.conv2d(out, k.reshape(shape), padding=pad)
    return out[0, 0]


def irregular_mask(
    maps: TissueMaps,
    centre: tuple[int, int],
    radius_mm: float,
    *,
    seed: int,
    irregularity: float = 0.3,
) -> Any:
    """A SYNTHETIC irregular lesion mask: a disc whose radius carries harmonics 2 to 6 of random
    phase and amplitude. ``centre`` is a cell ``(row, col)``."""
    import torch

    if not radius_mm >= 0 or not 0 <= irregularity < 1:
        raise ValueError(f"irregular_mask: radius {radius_mm} mm, irregularity {irregularity}")
    hy, hx = _cell_mm(maps)
    ny, nx = maps.pd.shape
    device = maps.pd.device
    y = (torch.arange(ny, device=device) - centre[0])[:, None] * hy
    x = (torch.arange(nx, device=device) - centre[1])[None] * hx
    # Drawn on the CPU so that one seed gives one lesion on every device.
    draws = torch.rand(10, generator=torch.Generator().manual_seed(int(seed)), dtype=torch.float64)
    amp, phase = (draws[:5] - 0.5) * 2, draws[5:] * 2 * math.pi
    weight = 1.0 / torch.arange(2, 7, dtype=torch.float64)
    amp = (amp * weight / weight.sum() * irregularity).tolist()
    angle = torch.atan2(y.expand(ny, nx), x.expand(ny, nx))
    radius = torch.full_like(angle, 1.0)
    for k, (a, p) in enumerate(zip(amp, phase.tolist(), strict=True), start=2):
        radius = radius + a * torch.cos(k * angle + p)
    return (x**2 + y**2).sqrt() < radius_mm * radius


def random_site(maps: TissueMaps, seed: int, *names: str) -> tuple[int, int]:
    """One cell ``(row, col)`` of the tissues ``names``, drawn from ``seed``."""
    cells = tissue_mask(maps, *names).nonzero()
    if not len(cells):
        raise ValueError(f"the maps have no {' or '.join(names)}")
    import torch

    g = torch.Generator().manual_seed(int(seed))
    row, col = cells[int(torch.randint(len(cells), (1,), generator=g))].tolist()
    return row, col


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
    hy, hx = _cell_mm(maps)
    return _blur(mask, (edge_mm / hy, edge_mm / hx))


def insert_lesion(maps: TissueMaps, mask: Any, *, kind: str, edge_mm: float = 1.0) -> TissueMaps:
    """A lesion of ``kind`` (one of :data:`KINDS`) where ``mask`` is, with a Gaussian edge of
    ``edge_mm`` (0 for none). ``mask`` is ``(y, x)``, bool or in [0, 1], on the maps' grid and
    device. Cells with no proton density stay as they are."""
    import torch

    if kind not in KINDS:
        raise ValueError(f"insert_lesion: unknown kind '{kind}'; known {sorted(KINDS)}")
    if isinstance(maps, Slab):
        raise ValueError("insert_lesion: a Slab is not supported; insert into its layers")
    if mask.shape != maps.pd.shape or mask.device != maps.pd.device:
        raise ValueError(
            f"insert_lesion: mask {tuple(mask.shape)} on {mask.device} is not on the maps' grid "
            f"{tuple(maps.pd.shape)} on {maps.pd.device}"
        )
    if not edge_mm >= 0:
        raise ValueError(f"insert_lesion: edge_mm must be 0 or more, got {edge_mm}")
    alpha = mask.float()
    if not bool(torch.isfinite(alpha).all()) or bool(((alpha < 0) | (alpha > 1)).any()):
        raise ValueError("insert_lesion: mask values must be in [0, 1]")
    row = KINDS[kind]
    out = paint(maps, soften(maps, alpha, edge_mm), _ratios(kind), row.host, row.label)
    entry = {"kind": kind, "edge_mm": float(edge_mm), "values": "3 T ratios", "simulated": True}
    return replace(
        out, record={**maps.record, "inserted": [*maps.record.get("inserted", []), entry]}
    )


def fill(maps: TissueMaps, mask: Any, values: dict, label: str) -> TissueMaps:
    """``maps`` with the cells of ``mask`` replaced by ``values`` and named ``label``."""
    import torch

    names = maps.label_names if label in maps.label_names else (*maps.label_names, label)
    changes = {
        name: torch.where(mask, value, getattr(maps, name)).float()
        for name, value in values.items()
        if name != "adc" or maps.adc_known
    }
    labels = torch.where(mask, names.index(label), maps.labels).to(torch.uint8)
    return replace(maps, **changes, labels=labels, label_names=names)


def values_of(maps: TissueMaps, names: Sequence[str], table: str) -> dict:
    """Median values of the tissues ``names`` in ``maps``, or the 3 T table's of ``table``."""
    cells = tissue_mask(maps, *names)
    if bool(cells.any()):
        return {q: getattr(maps, q)[cells].median() for q in ("t1_ms", "t2_ms", "pd", "adc")}
    out = {q: table_value(table, q.removesuffix("_ms"), 3.0) for q in ("t1_ms", "t2_ms", "pd")}
    return out | {"adc": table_value(table, "adc", 3.0) * 1e-3}


def without_lesion(maps: TissueMaps) -> TissueMaps:
    """``maps`` with any lesion replaced by white matter, the tissue assumed to have been there."""
    old = maps.lesion >= 0.5
    if not bool(old.any()):
        return maps
    host = values_of(maps, ("white_matter",), "white_matter")
    out = fill(maps, old, host, "white_matter")
    return replace(out, lesion=out.lesion.masked_fill(old, 0.0))


def displace(maps: TissueMaps, centre: tuple[float, float], area_mm2: float) -> TissueMaps:
    """The radial incompressible displacement that adds ``area_mm2`` at ``centre`` (cells).

    Outside the added disc its Jacobian is 1, so tissue keeps its area. Skull and scalp stay; what
    is pushed into them is lost, the outer CSF first.
    """
    import torch

    if area_mm2 == 0:
        return maps
    hy, hx = _cell_mm(maps)
    ny, nx = maps.pd.shape
    device = maps.pd.device
    y = (torch.arange(ny, device=device) - centre[0])[:, None].expand(ny, nx) * hy
    x = (torch.arange(nx, device=device) - centre[1])[None].expand(ny, nx) * hx
    r2 = x**2 + y**2
    scale = ((r2 - area_mm2 / math.pi).clamp_min(0) / r2.clamp_min((hy / 2) ** 2)).sqrt()
    row = (centre[0] + y * scale / hy).round().long().clamp(0, ny - 1)
    col = (centre[1] + x * scale / hx).round().long().clamp(0, nx - 1)
    movable = ~tissue_mask(maps, "background", "fat", "bone", "cortical_bone", "other")
    moves = movable & movable[row, col]
    changes = {}
    for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion"):
        value = getattr(maps, name)
        changes[name] = torch.where(moves, value[row, col], value)
    return replace(maps, **changes)
