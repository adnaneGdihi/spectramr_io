"""A metal implant in a patient: no signal inside, a field outside, and the signal that field takes away.
SIMULATED.

``with_implant`` puts an :class:`~spectramr_io.implant_shapes.Implant` into tissue maps. The metal gives no
signal. Its susceptibility makes the dipole field of ``patient_susceptibility.susceptibility_field``, which goes
into ``maps.b0_hz``: the scanner twin then distorts the image along the readout by itself. How far the
field changes across a voxel is returned for ``ScannerCondition.b0_spread_hz``, whose T2* loss is none
at a spin echo.

Not modelled: distortion across the slice. A slice-selective pulse excites tissue whose field is
off by a kHz in another place, or not at all; here every cell of the slice is excited, whatever its field, so
the pile-up along z, and what multispectral sequences do about it, are missing. Metal is taken as
magnetised by the main field alone, linearly. RF shielding is one falling number, not currents.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from spectramr_io.implant_shapes import METALS, TISSUE_PPM, Implant
from spectramr_io.patient_field import carry_b0
from spectramr_io.patient_susceptibility import B0, GAMMA, intravoxel_spread, susceptibility_field
from spectramr_io.scanner_fields import positions
from spectramr_io.tissue_maps import Slab, TissueMaps
from spectramr_io.tissue_ops import fill

__all__ = ["METAL_LABEL", "Implanted", "implant_shift", "with_implant"]

METAL_LABEL = "metal"
#: Cells along an edge of each of the nested grids of the field. The implant fills at most the middle half.
CELLS = 128


@dataclass(frozen=True)
class Implanted:
    """``maps`` as they were given (a slice or a tuple of slices) with the implant; ``b0_spread_hz``
    ``(3, h, w)`` or ``(3, L, h, w)`` and ``b1_scale`` ``(h, w)`` or ``(L, h, w)`` are for the
    ``ScannerCondition`` (multiply the shielding into a ``b1_scale`` of your own)."""

    maps: Any
    b0_spread_hz: Any
    b1_scale: Any


def _metal(implant: Implant, where: Any, cell: float) -> Any:
    """Susceptibility over tissue, ppm, of the cells at ``where``, the share of metal in each counted."""
    import torch

    chi = torch.zeros_like(where[0])
    for part in implant.parts:
        share = (0.5 - part.distance(where) / cell).clamp(0, 1)
        own = part.fill * (METALS[part.metal].ppm - TISSUE_PPM)
        chi = chi + share * (own - chi)
    return chi


def implant_shift(implant: Implant, where: Any, b0: Any, *, cells: int = CELLS) -> Any:
    """The relative field shift, ppm, that ``implant`` makes at the points ``where`` ``(3, ...)`` mm in a static
    field along ``b0`` ``(x, y, z)``, float32 on the points' device.

    It is computed on nested cubic grids of ``cells`` per edge about the implant, each twice as wide as
    the one before; a point reads the finest whose middle half holds it. The metal is resolved to
    1/``cells`` of 4 times its reach, which for a hip is a few millimetres."""
    import torch

    if cells < 16 or cells % 4:
        raise ValueError(f"implant_shift: cells must be a multiple of 4 from 16 on, got {cells}")
    centre, reach = implant.box()
    offset = (where - where.new_tensor(centre).reshape(3, *[1] * (where.ndim - 1))).float()
    far = offset.abs().amax(0)
    cell = 4.0 * reach / (cells - 4)
    axis = (torch.arange(cells, device=where.device, dtype=torch.float32) + 0.5 - cells / 2) * cell
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    middle = torch.stack([x, y, z]) + where.new_tensor(centre).float()[:, None, None, None]
    chi = _metal(implant, middle, cell)
    out = torch.zeros_like(far)
    todo = torch.ones_like(far, dtype=torch.bool)
    levels = 1 + max(0, math.ceil(math.log2(max(float(far.max()), 1e-6) / (cells * cell / 4))))
    for level in range(levels):
        shift = susceptibility_field(chi, (cell, cell, cell), b0)
        held = todo & ((far <= cells * cell / 4) | (level == levels - 1))
        at = offset / (0.5 * cell * (cells - 1))
        points = torch.stack([at[0], at[1], at[2]], -1).reshape(1, 1, 1, -1, 3)
        seen = torch.nn.functional.grid_sample(
            shift[None, None], points, mode="bilinear", padding_mode="border", align_corners=True
        )
        out = torch.where(held, seen.reshape(out.shape), out)
        todo = todo & ~held
        chi = torch.nn.functional.avg_pool3d(chi[None, None], 2)[0, 0]
        chi = torch.nn.functional.pad(chi, [cells // 4] * 6)
        cell *= 2.0
    return out


def _heights(layers: Sequence[Any], z_mm: Any) -> list[float]:
    if z_mm is not None:
        given = [float(z_mm)] if isinstance(z_mm, (int, float)) else [float(v) for v in z_mm]
        if len(given) != len(layers):
            raise ValueError(f"with_implant: {len(given)} heights for {len(layers)} slices")
        return given
    if any("slice_z_mm" not in m.record for m in layers):
        raise ValueError(
            "with_implant: the maps hold no slice_z_mm in their record; give z_mm, one height per slice"
        )
    return [float(m.record["slice_z_mm"]) for m in layers]


def with_implant(
    maps: Any,
    implant: Implant,
    *,
    z_mm: Any = None,
    b0: tuple[float, float, float] | None = None,
    rf_shielding: tuple[float, float] | None = None,
    cells: int = CELLS,
) -> Implanted:
    """``maps``, a slice or a sequence of slices of one patient, with ``implant`` in it.

    ``z_mm`` is the height of each slice, else the ``slice_z_mm`` of its record; ``b0`` the direction of the static
    field, else that of the anatomy. ``rf_shielding`` is ``(share, reach_mm)``: the transmit field is ``1 -
    share exp(-d / reach_mm)`` at the distance ``d`` from the metal, an assumption, off by default. A
    Slab is refused: give its layers."""
    import torch

    if isinstance(maps, Slab):
        raise ValueError("with_implant: takes slices, not a Slab; give maps.layers")
    single = isinstance(maps, TissueMaps)
    layers = [maps] if single else list(maps)
    if not layers:
        raise ValueError("with_implant: no slices")
    if b0 is None:
        anatomy = layers[0].record.get("anatomy")
        if anatomy not in B0:
            raise ValueError("with_implant: give b0, the direction (x, y, z) of the static field")
        b0 = B0[anatomy]
    if rf_shielding is not None and not (0 <= rf_shielding[0] <= 1 and rf_shielding[1] > 0):
        raise ValueError(f"rf_shielding is (share in [0, 1], reach_mm > 0), got {rf_shielding}")
    where, thick = [], []
    for m, z in zip(layers, _heights(layers, z_mm), strict=True):
        h, w = m.pd.shape
        matrix = (h // m.oversample, w // m.oversample)
        where.append(positions((h, w), matrix, m.fov_mm, offset_mm=z, device=m.pd.device).float())
        thick.append(0.5 * float(m.slice_mm))
    at = torch.stack(where, 1)
    half = at.new_tensor(thick)[:, None, None]
    up, down = at.clone(), at.clone()
    up[2] += half
    down[2] -= half
    hertz = GAMMA * 1e-6 * float(layers[0].field_t)
    faces = implant_shift(implant, torch.stack([at, up, down], 1), b0, cells=cells) * hertz
    distance = torch.stack([p.distance(at) for p in implant.parts]).amin(0)
    out = []
    for i, m in enumerate(layers):
        void = {k: at.new_tensor(v) for k, v in (("t1_ms", 1.0), ("t2_ms", 1.0), ("pd", 0.0))}
        void |= {"adc": at.new_tensor(0.0), "ppm": at.new_tensor(0.0)}
        new = fill(m, distance[i] <= 0, void, METAL_LABEL)
        own = faces[0, i] if m.b0_hz is None else m.b0_hz + faces[0, i]
        note = {
            "name": implant.name, "parts": [repr(p) for p in implant.parts], "b0": list(b0),
            "susceptibility_ppm": {p.metal: METALS[p.metal].ppm for p in implant.parts},
            "rf_shielding": rf_shielding, "simulated": "SIMULATED",
        }  # fmt: skip
        listed = [*m.record.get("implants", []), note]
        out.append(replace(carry_b0(new, own), record={**m.record, "implants": listed}))
    spread = intravoxel_spread(faces[0], (faces[1] - faces[2]).abs())
    if rf_shielding is None:
        b1 = torch.ones_like(distance)
    else:
        share, reach = rf_shielding
        b1 = 1.0 - share * torch.exp(-distance.clamp_min(0) / reach)
    if single:
        return Implanted(out[0], spread[:, 0], b1[0])
    return Implanted(tuple(out), spread, b1)
