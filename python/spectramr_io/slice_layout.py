"""The slices an object is made of and where their cells lie: the one check and the one lookup behind the branches that take proton maps."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from spectramr_io.scanner_fields import positions
from spectramr_io.tissue_maps import Slab, TissueMaps

__all__ = ["cell_positions", "layers_of", "one_slice", "slice_heights", "stack_positions"]


def one_slice(maps: Any, op: str, *, protons: bool = False) -> None:
    """Refuses, in the name of ``op``, what is not the ``TissueMaps`` of one slice; with ``protons``, for a scan of another nucleus, maps of
    another nucleus and flowing blood too."""
    if not isinstance(maps, TissueMaps) or isinstance(maps, Slab):
        raise ValueError(f"{op}: needs the TissueMaps of one slice; map it over the slices")
    if protons and "nucleus" in maps.record:
        raise ValueError(f"{op}: these are the maps of {maps.record['nucleus']} already")
    if protons and maps.flow is not None:
        raise ValueError(f"{op}: flowing blood is not served; replace(maps, flow=None)")


def layers_of(maps: Any, op: str) -> tuple[TissueMaps, ...]:
    """The slices of a slice, a Slab or a sequence of slices."""
    layers = maps.layers if isinstance(maps, Slab) else maps
    layers = (layers,) if isinstance(layers, TissueMaps) else tuple(layers)
    if not layers or not all(isinstance(m, TissueMaps) and not isinstance(m, Slab) for m in layers):
        raise ValueError(f"{op}: needs the TissueMaps of a slice, a Slab or a sequence of slices")
    return layers


def slice_heights(layers: Sequence[TissueMaps], z_mm: Any, op: str) -> list[float]:
    """The height of each slice: ``z_mm``, a number or one for each, else the ``slice_z_mm`` of its record."""
    if z_mm is not None:
        given = [float(z_mm)] if isinstance(z_mm, (int, float)) else [float(v) for v in z_mm]
        if len(given) != len(layers):
            raise ValueError(f"{op}: {len(given)} heights for {len(layers)} slices")
        return given
    if any(m.record.get("slice_z_mm") is None for m in layers):
        raise ValueError(
            f"{op}: the maps hold no slice_z_mm in their record; give z_mm, one height per slice"
        )
    return [float(m.record["slice_z_mm"]) for m in layers]


def cell_positions(maps: TissueMaps, z_mm: float = 0.0) -> Any:
    """``(3, h, w)`` float64 x, y, z in mm of the cells of a slice at ``z_mm``."""
    (h, w), os = maps.pd.shape, maps.oversample
    return positions((h, w), (h // os, w // os), maps.fov_mm, offset_mm=z_mm, device=maps.pd.device)


def stack_positions(layers: Sequence[TissueMaps], z_mm: Any, op: str) -> Any:
    """``(3, z, h, w)`` float64 mm of the cells of slices at :func:`slice_heights`."""
    import torch

    heights = slice_heights(layers, z_mm, op)
    return torch.stack([cell_positions(m, z) for m, z in zip(layers, heights, strict=True)], 1)
