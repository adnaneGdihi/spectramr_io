"""One patient at every resolution: disease is drawn and grown on a fixed physical grid, and the
maps of that grid are averaged over the cells of the scan's object grid.

Render (or resample) the patient with cells of :data:`GRID_MM`, apply ``patient_course.course`` or
``tumour_growth.grow_tumour`` there, then :func:`sample_maps`. Sites, lesion outlines, growth and
displacement then do not depend on the scan's matrix. A single slice has no through-plane extent; a
Slab is sampled layer by layer, so a thick slice holds the average of its thickness. Runs on the
device of the maps.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from spectramr_io.tissue_maps import Slab, TissueMaps, slab

__all__ = ["GRID_MM", "cell_average", "grid_cells", "sample_maps"]

#: Largest cell of the growth grid, from the convergence test of ``docs/patient-twin.md``.
GRID_MM = 1.0


def grid_cells(fov_mm: float, grid_mm: float = GRID_MM) -> int:
    """Cells of at most ``grid_mm`` over ``fov_mm``."""
    import math

    if not (fov_mm > 0 and grid_mm > 0):
        raise ValueError(f"grid_cells: fov {fov_mm} mm, grid {grid_mm} mm")
    return math.ceil(fov_mm / grid_mm - 1e-9)


def _weights(source: int, target: int, like: Any) -> Any:
    """``(target, source)`` weights of one axis over the same field of view. A coarser target cell
    averages the source cells by overlap; a finer one averages the linear interpolation of them, so
    that no value is copied from the nearest cell."""
    import torch

    if target <= source:
        edges = torch.arange(target + 1, device=like.device, dtype=torch.float64) * source / target
        cell = torch.arange(source, device=like.device, dtype=torch.float64)
        overlap = torch.minimum(edges[1:, None], cell + 1) - torch.maximum(edges[:-1, None], cell)
        return (overlap.clamp_min(0) * target / source).to(like.dtype)
    points = 8  # per target cell
    at = torch.arange(target * points, device=like.device, dtype=torch.float64) + 0.5
    at = (at * source / (target * points) - 0.5).clamp(0, source - 1)
    low = at.floor().clamp(max=max(source - 2, 0))
    high = torch.zeros(target * points, source, device=like.device, dtype=torch.float64)
    index = low.long()
    high.scatter_(1, index[:, None], (1 - (at - low))[:, None])
    high.scatter_add_(1, (index + 1).clamp(max=source - 1)[:, None], (at - low)[:, None])
    return high.reshape(target, points, source).mean(1).to(like.dtype)


def cell_average(values: Any, shape: tuple[int, int]) -> Any:
    """``values`` ``(..., y, x)`` on the grid ``shape`` of the same field of view."""
    wy = _weights(values.shape[-2], shape[0], values)
    wx = _weights(values.shape[-1], shape[1], values)
    return wy @ values @ wx.T


def sample_maps(maps: Any, shape: tuple[int, int], *, oversample: int = 2) -> Any:
    """``maps`` (a slice or a Slab) on an object grid of ``shape`` cells with ``oversample`` cells
    per pixel. T1, T2, ADC and ppm are the PD-weighted averages over the cell, as a Slab's are
    through the slice; PD and the lesion share are plain averages; the label is the most frequent."""
    import torch

    if isinstance(maps, Slab):
        if "pools" in maps.record:
            raise ValueError("sample_maps: this Slab holds pools of one slice; sample before")
        return slab([sample_maps(m, shape, oversample=oversample) for m in maps.layers])
    if not isinstance(maps, TissueMaps):
        raise TypeError("sample_maps: needs TissueMaps or a Slab")
    pd = cell_average(maps.pd, shape)

    def weighted(name: str) -> Any:
        value = getattr(maps, name)
        out = cell_average(value * maps.pd, shape) / pd.clamp_min(1e-9)
        # A cell without protons keeps the plain average.
        return torch.where(pd > 1e-9, out, cell_average(value, shape)).float()

    present = maps.labels.unique()
    share = torch.stack([cell_average((maps.labels == k).float(), shape) for k in present])
    record = {**maps.record, "growth_grid_mm": maps.fov_mm[1] / maps.pd.shape[-1]}
    return replace(
        maps,
        t1_ms=weighted("t1_ms"),
        t2_ms=weighted("t2_ms"),
        adc=weighted("adc"),
        ppm=weighted("ppm"),
        b0_hz=None if maps.b0_hz is None else weighted("b0_hz"),
        pd=pd.float(),
        lesion=cell_average(maps.lesion, shape).clamp(0, 1).float(),
        labels=present[share.argmax(0)],
        oversample=oversample,
        record=record,
    )
