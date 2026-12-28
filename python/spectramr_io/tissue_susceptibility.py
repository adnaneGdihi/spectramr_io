"""The field that blood, calcium and iron make around themselves, as the off-resonance of the tissue.

``patient_susceptibility`` has the field of gas and air on a coarse stack; this one adds that of the small
bodies the maps hold, on the grid of the maps, with the same dipole convolution. SIMULATED. Runs on the
device of the maps.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from spectramr_io.blood_products import HAEMOSIDERIN, chi_ppm
from spectramr_io.patient_field import carry_b0
from spectramr_io.patient_susceptibility import B0, GAMMA, susceptibility_field
from spectramr_io.tissue_maps import Slab, TissueMaps
from spectramr_io.tissue_ops import stack, tissue_mask

__all__ = ["PAD_MM", "carry_susceptibility", "susceptibility_b0", "susceptibility_map"]

#: Room on either side of the maps, mm: the convolution is periodic.
PAD_MM = 40.0
#: What closes a body of these cells above and below a single slice.
_WALLS = {"haemorrhage_chronic": HAEMOSIDERIN}


def susceptibility_map(maps: TissueMaps) -> Any:
    """ppm over the tissue around, float32 on the grid of ``maps`` (one slice or a stack): each label's
    ``record["susceptibility_ppm"]`` or :data:`blood_products.MAGNETIC`, 0 for all others."""
    import torch

    per = [chi_ppm(name, maps.record) for name in maps.label_names]
    table = torch.tensor(per, dtype=torch.float32, device=maps.labels.device)
    return table[maps.labels.long()]


def _heights(cells: Any, steps: tuple[float, float]) -> Any:
    """How far the bodies that a slice cuts in the bool ``cells`` reach above and below it, mm: the union of the
    balls that fit into each section, so a disc is the middle of a ball."""
    import torch

    scale = torch.tensor(steps, dtype=torch.float32, device=cells.device)
    near = torch.nn.functional.max_pool2d(cells[None].float(), 3, 1, 1)[0] > 0
    inside, border = cells.nonzero() * scale, (near & ~cells).nonzero() * scale
    if not len(border):
        raise ValueError("susceptibility_b0: the magnetic tissue fills the whole slice")
    parts = inside.split(4096)
    room = torch.cat([torch.cdist(p, border).amin(1) for p in parts]) - 0.5 * float(scale.min())
    square = [(room**2 - torch.cdist(p, inside) ** 2).amax(1) for p in parts]
    out = torch.zeros(cells.shape, device=cells.device)
    out[cells] = torch.cat(square).clamp_min(0).sqrt()
    return out


def _bodies(maps: TissueMaps) -> tuple[Any, float]:
    """The susceptibility ``(z, y, x)`` of the bodies that the slice ``maps`` cuts, which is its middle layer, and
    the distance of the layers in mm."""
    import torch

    steps = (maps.fov_mm[0] / maps.pd.shape[-2], maps.fov_mm[1] / maps.pd.shape[-1])
    hz = max(*steps, 1.0)
    chi = susceptibility_map(maps)
    walled = {name: tissue_mask(maps, name) for name in _WALLS}
    cells = (chi != 0) | torch.stack(list(walled.values())).any(0)
    high = _heights(cells, steps)
    half = math.floor(float(high.max()) / hz)
    z = (torch.arange(2 * half + 1, device=chi.device) - half).abs()[:, None, None] * hz
    out = torch.where(z <= high, chi, 0.0)
    for name, inner in walled.items():
        if bool(inner.any()):
            above = inner & (z > _heights(inner, steps)) & (z <= high)
            out = torch.where(above, chi_ppm(_WALLS[name], maps.record), out)
    return out, hz


def susceptibility_b0(maps: Any, b0: Sequence[float] | None = None) -> Any:
    """The off-resonance in Hz that blood, calcium and iron in ``maps`` make, in every cell of its slices, float32.

    ``b0`` is the direction ``(x, y, z)`` of the static field; None is that of the anatomy. A stack holds the bodies
    it shows, which end at its first and last layer; those that a single slice cuts are taken as round, as far
    above and below it as they are wide.
    """
    import torch

    volume, _ = stack(maps, "susceptibility_b0")
    if not bool(susceptibility_map(volume).any()):
        return torch.zeros_like(volume.pd)
    alone = volume.pd.ndim == 2
    ny, nx = volume.pd.shape[-2:]
    hy, hx = volume.fov_mm[0] / ny, volume.fov_mm[1] / nx
    if alone:
        chi, hz = _bodies(volume)
        first, sub = len(chi) // 2, len(chi)
    else:
        # A layer is thicker than a cell is wide: an odd number of sublayers keeps its centre on one of them.
        sub = min(9, max(1, 2 * round(volume.slice_mm / max(hy, hx) / 2) - 1))
        chi, hz = susceptibility_map(volume).repeat_interleave(sub, 0), volume.slice_mm / sub
        first = sub // 2
    room = [math.ceil(PAD_MM / h) for h in (hx, hy, hz)]
    padded = torch.nn.functional.pad(chi, [room[0]] * 2 + [room[1]] * 2 + [room[2]] * 2)
    if b0 is None:
        b0 = B0[volume.record["anatomy"]] if "anatomy" in volume.record else (0.0, 0.0, 1.0)
    shift = susceptibility_field(padded, (hz, hy, hx), b0)
    inner = shift[
        room[2] + first : room[2] + len(chi) : sub, room[1] : room[1] + ny, room[0] : room[0] + nx
    ]
    field = inner * (GAMMA * 1e-6 * float(volume.field_t))
    return field[0] if alone else field


def carry_susceptibility(maps: Any, b0: Sequence[float] | None = None) -> Any:
    """``maps`` whose blood, calcium and iron make their field (:func:`susceptibility_b0`), added to the
    ``b0_hz`` that the tissue has. Maps without any come back as they are. Apply it once, after the last change
    of the tissue; a second time is refused."""
    import torch

    layers = maps.layers if isinstance(maps, Slab) else maps
    layers = [layers] if isinstance(layers, TissueMaps) else list(layers)
    if any("susceptibility_field" in m.record for m in layers):
        raise ValueError("carry_susceptibility: these maps already carry this field")
    names = [n for n in layers[0].label_names if chi_ppm(n, layers[0].record)]
    if not any(bool(tissue_mask(m, *names).any()) for m in layers):
        return maps
    field = susceptibility_b0(maps, b0)
    whole = field if field.ndim == 3 else field[None]
    whole = whole + torch.stack(
        [torch.zeros_like(m.pd) if m.b0_hz is None else m.b0_hz for m in layers]
    )
    note = {"susceptibility_field": "SIMULATED: dipole field of blood, calcium and iron"}

    def noted(m: Any) -> Any:
        more = {"layers": tuple(map(noted, m.layers))} if isinstance(m, Slab) else {}
        return replace(m, record={**m.record, **note}, **more)

    out = carry_b0(maps, whole if field.ndim == 3 else whole[0])
    return noted(out) if isinstance(out, TissueMaps) else tuple(map(noted, out))
