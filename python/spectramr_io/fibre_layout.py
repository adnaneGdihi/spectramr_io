"""Where the fibres of the white matter run: up to three populations per cell, each with a direction and
a share, SIMULATED.

``anatomical_layout`` is a drawing of the large systems in the coordinates of the brain, not
tractography: callosal fibres that cross the midline over the ventricles and fan forward and
backward at the genu and the splenium, projection fibres that converge from the cortex on the
internal capsule and the brain stem, and association fibres that run front to back along the
side of the brain. They cross in the centrum semiovale. ``synthetic_layout`` has no anatomy.
Every shape and width here is an assumption.
"""

from __future__ import annotations

import math
from typing import Any

from spectramr_io.scanner_fields import positions
from spectramr_io.tissue_maps import TissueMaps
from spectramr_io.tissue_micro import smooth_direction
from spectramr_io.tissue_ops import NUCLEI, blur, spacing, tissue_mask

__all__ = ["LAYOUTS", "POPULATIONS", "anatomical_layout", "strongest", "synthetic_layout"]

#: The fibre populations of the anatomical layout, in the order of its axes.
POPULATIONS = ("callosal", "projection", "association")
#: Share below which a population is left out of a cell, so that one direction rules alone.
LEAST_SHARE = 0.12
#: Reach of the wall of a ventricle, mm, within which fibres turn along it.
WALL_MM = 4.0


def _unit(v: Any) -> Any:
    return v / v.norm(dim=0, keepdim=True).clamp_min(1e-6)


def _window(v: Any, centre: float, width: float) -> Any:
    return (-(((v - centre) / width) ** 2)).exp()


def strongest(directions: Any, shares: Any, count: int) -> tuple[Any, Any]:
    """The ``count`` largest populations of each cell, largest first; their shares add to 1."""
    import torch

    order = shares.argsort(dim=0, descending=True, stable=True)[:count]
    shares = shares.gather(0, order)
    shares = torch.where(shares < LEAST_SHARE * shares[:1], 0.0, shares)
    index = order[:, None].expand(-1, 3, *order.shape[1:])
    return directions.gather(0, index), shares / shares.sum(0).clamp_min(1e-12)


def _along_ventricle(maps: TissueMaps, directions: Any) -> Any:
    """``directions`` without the part that would enter the wall of a ventricle nearby."""
    import torch

    steps = spacing(maps)
    near = blur(tissue_mask(maps, "ventricle"), [WALL_MM / h for h in steps])
    gy, gx = torch.gradient(near, spacing=[float(h) for h in steps])
    size = (gx**2 + gy**2).sqrt()
    normal = torch.stack([gx, gy, torch.zeros_like(gx)]) / size.clamp_min(1e-9)
    # The slope of a blurred straight wall at the wall itself is 1 / (sqrt(2 pi) sigma).
    share = (size * math.sqrt(2 * math.pi) * WALL_MM).clamp(0, 1)
    turned = directions - share * (directions * normal).sum(1, keepdim=True) * normal
    # A fibre straight at the wall has no other direction in the plane: it turns to the slice axis.
    axis = torch.zeros_like(turned)
    axis[:, 2] = 1.0
    lost = turned.norm(dim=1, keepdim=True) < 0.2
    return torch.where(lost, axis, turned)


def anatomical_layout(maps: TissueMaps, seed: int | None = None) -> tuple[Any, Any]:
    """``(directions (3, 3, h, w), shares (3, h, w))`` of :data:`POPULATIONS` at one brain slice, in the
    axes ``(x, y, z)``: right to left, front to back, foot to head. ``seed`` is unused."""
    import torch

    semi = maps.record.get("pial_semi_axes_mm")
    if maps.record.get("anatomy") != "brain" or semi is None or "slice_z_mm" not in maps.record:
        raise ValueError(
            "anatomical fibres need a slice of a brain of the patient twin (anatomy, slice_z_mm and "
            "pial_semi_axes_mm in its record); use layout='synthetic'"
        )
    shape = tuple(maps.pd.shape)
    matrix = (shape[0] // maps.oversample, shape[1] // maps.oversample)
    z = float(maps.record["slice_z_mm"])
    x, y, _ = positions(shape, matrix, maps.fov_mm, device=maps.pd.device).float()
    u, v, w = x / semi[0], y / semi[1], z / semi[2]
    side, wide = torch.sign(x), u.abs()
    one, zero = torch.ones_like(u), torch.zeros_like(u)

    # Callosal: across at the midline, turning up beside it and forward or back at the two ends.
    end = (v / 0.45).clamp(-1, 1)
    turn = (wide / 0.45).clamp(0, 1) * math.radians(60.0)
    callosal = torch.stack([
        torch.cos(turn), side * end * torch.sin(turn), side * (1 - end.abs()) * torch.sin(turn),
    ])  # fmt: skip
    # Projection: a fan that closes on the internal capsule, 0.33 of the half width from the midline.
    open_ = max(0.0, w)
    projection = torch.stack([
        1.4 * open_ * side * (wide - 0.33 * (1 - open_)), 0.8 * open_ * v, one,
    ])  # fmt: skip
    # Association: along the ellipse of the brain, front to back at its side.
    association = torch.stack([-v / semi[1], u / semi[0], zero])

    height = math.exp(-(((w - 0.3) / 0.25) ** 2))
    shares = torch.stack([
        height * (_window(u, 0.0, 0.35) + 0.35 * _window(wide, 0.5, 0.25)) + 0.05,
        _window(wide, 0.33 + 0.12 * open_, 0.14) + 0.35 * max(0.0, w) ** 0.5 * one + 0.1,
        _window(wide, 0.62, 0.13) * _window(v, 0.0, 0.8) + 0.05,
    ])  # fmt: skip
    stem = tissue_mask(maps, "cerebellum_brainstem", "deep_grey", *NUCLEI)
    shares = torch.where(stem, shares.new_tensor([0.0, 1.0, 0.0])[:, None, None], shares)
    directions = torch.stack([_unit(d) for d in (callosal, projection, association)])
    directions = _along_ventricle(maps, directions)
    directions = directions / directions.norm(dim=1, keepdim=True).clamp_min(1e-6)
    return directions, shares / shares.sum(0)


def synthetic_layout(maps: TissueMaps, seed: int | None) -> tuple[Any, Any]:
    """Three smooth fields of directions and their shares, all drawn from ``seed``."""
    import torch

    if seed is None:
        raise ValueError("synthetic fibres need a seed")
    fields = [smooth_direction(maps, int(seed) + 7919 * i).movedim(-1, 0) for i in range(4)]
    return torch.stack(fields[:3]), fields[3] ** 2


#: The layouts of ``tissue_fibres.Microstructure.layout``: ``(maps, seed) -> (directions, shares)``.
LAYOUTS = {"anatomical": anatomical_layout, "synthetic": synthetic_layout}
