"""Drawn veins that drain active regions. SIMULATED.

A vessel painted into the slices (``vessel_volume.paint_vessels``, ``net_volume.paint_nets``) can be the vein of the regions near it: each of
its cells takes the late BOLD course of the nearest region within a reach. That a cell carries the blood of one region alone, and
the reach, are ASSUMPTIONS; no flow divides the blood of several. Runs on the device of the maps.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from spectramr_io.functional_layout import heights
from spectramr_io.tissue_ops import tissue_mask

__all__ = ["drained"]


def _vessel_cells(maps: Sequence[Any], names: Sequence[str]) -> Any:
    """Bool ``(slice, h, w)``: the blood of the painted vessels and nets ``names``."""
    import torch

    from spectramr_io.vessel_flow import _positions
    from spectramr_io.vessel_path import near_path

    record = maps[0].record
    paths, nets = record.get("vessel_paths", {}), record.get("vessel_nets", {})
    if missing := sorted(set(names) - set(paths) - set(nets)):
        raise ValueError(
            f"Veins: no painted vessel {missing}; the slices have {sorted([*paths, *nets])}, paint them first"
        )
    tubes = [t for n in names for t in (nets[n].parts.values() if n in nets else [paths[n]])]
    y, x = _positions(maps[0])
    size = (*(f / n for f, n in zip(maps[0].fov_mm, maps[0].pd.shape, strict=True)), float(maps[0].slice_mm))  # fmt: skip
    z = np.asarray(heights(maps), dtype=np.float64)
    out = torch.zeros((len(maps), *maps[0].pd.shape), dtype=torch.bool, device=maps[0].pd.device)
    for tube in tubes:
        out.view(-1)[near_path(tube, y, x, z, size)[0]] = True
    return out & torch.stack([tissue_mask(m, "blood") for m in maps])


def drained(maps: Sequence[Any], masks: Any, names: Sequence[str], reach_mm: float) -> Any:
    """Bool ``(region, slice, h, w)``: the cells of the vessels ``names`` within ``reach_mm`` of a region of ``masks``, each with its
    nearest one."""
    import torch

    from spectramr_io.vessel_flow import _positions

    y, x = _positions(maps[0])
    z = torch.as_tensor(heights(maps), dtype=torch.float32, device=x.device)
    place = torch.stack([v.float().expand(masks.shape[1:]) for v in (x, y, z[:, None, None])], -1)
    blood = _vessel_cells(maps, names) & ~masks.any(0)
    vein = place[blood]
    least = vein.new_full((len(masks), len(vein)), math.inf)
    for r, mask in enumerate(masks):
        region = place[mask]
        for i in range(0, len(vein) if len(region) else 0, 4096):
            least[r, i : i + 4096] = torch.cdist(vein[i : i + 4096], region).amin(1)
    far, which = least.min(0) if len(vein) else (least.sum(0), least.sum(0).long())
    if not bool((far <= reach_mm).any()):
        raise ValueError(
            f"Veins: no blood of {list(names)} lies within {reach_mm:g} mm of an active region; raise reach_mm or move the region"
        )
    out = torch.zeros_like(masks)
    index = blood.nonzero()[far <= reach_mm]
    out[which[far <= reach_mm], index[:, 0], index[:, 1], index[:, 2]] = True
    return out
