"""The object a scanner images: tissue maps of one slice. Neutral between the two twins, which
both import this module; it imports neither."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from typing import Any

from spectramr_io.nuclei import GAMMA_MHZ_T

__all__ = [
    "NONE_MS",
    "Slab",
    "TissueMaps",
    "decay_exponent",
    "refuse_tensor",
    "slab",
    "t2_prime_of",
    "whole_thickness",
]

#: T2' of a cell without reversible dephasing, ms: ``play`` wants a positive number everywhere.
NONE_MS = 1e12


@dataclass(frozen=True)
class TissueMaps:
    """Maps ``(ny * oversample, nx * oversample)`` on one device, axes ``(y, x)``.

    ``t1_ms``, ``t2_ms`` in ms; ``pd`` relative to CSF; ``adc`` in mm^2/s (all zero, and
    meaningless, when ``adc_known`` is false); ``ppm`` the chemical shift; ``labels`` uint8
    indexing ``label_names``; ``lesion`` 1 inside a lesion. ``fov_mm`` is ``(y, x)``. ``flow``
    (a ``blood_flow.BloodFlow`` or ``velocity_field.VelocityField``) makes blood move; None: rests.
    ``r2_prime`` ``{tissue: 1/s}`` is the reversible dephasing (``tissue_dephasing``); None: none.
    ``b0_hz`` ``(h, w)`` is the off-resonance that the tissue makes, which moves with it
    (``patient_field.carry_b0``); None: none. It is no part of ``ppm``, which says what is fat.
    ``diffusion`` float32 ``(6, h, w)`` is a diffusion tensor ``xx, yy, zz, xy, xz, yz`` in mm^2/s, x the
    column, y the row and z the slice axis, that ``scan`` uses in place of ``adc`` (``tissue_fibres``).
    """

    t1_ms: Any
    t2_ms: Any
    pd: Any
    adc: Any
    ppm: Any
    labels: Any
    lesion: Any
    adc_known: bool
    field_t: float
    fov_mm: tuple[float, float]
    slice_mm: float
    label_names: tuple[str, ...]
    record: dict = field(default_factory=dict)
    oversample: int = 2
    simulated: bool = True
    flow: Any = None
    r2_prime: Any = None
    b0_hz: Any = None
    diffusion: Any = None


@dataclass(frozen=True)
class Slab(TissueMaps):
    """A thick slice of several thin ``layers``. The maps are the averages through the slice, with
    PD as weight; ``scan`` adds the signals of the layers instead, as a voxel does."""

    layers: tuple[TissueMaps, ...] = ()


#: Cells with a chemical shift below this, in ppm from water, are fat.
FAT_PPM = -1.0
#: The record key of a layer that holds one line of fat alone (``fat_spectrum``), which may lie beside water.
FAT_LINE = "fat_line"


def fat_cells(maps: Any) -> Any:
    """Which cells are fat: the one place that says so, by their chemical shift, or all that a layer of
    one line of fat holds."""
    if FAT_LINE in getattr(maps, "record", {}):
        return maps.pd > 0
    return maps.ppm < FAT_PPM


def total_ppm(maps: Any) -> Any:
    """The chemical shift and the field of the tissue together, for the phase of a signal."""
    if getattr(maps, "b0_hz", None) is None:
        return maps.ppm
    return (maps.ppm + maps.b0_hz.double() / (GAMMA_MHZ_T * float(maps.field_t))).to(maps.ppm)


def decay_exponent(maps: Any, b: float, b_tensor: Any) -> Any:
    """``b ADC`` of every cell in float64, or ``B : D`` where ``maps`` hold a diffusion tensor."""
    tensor = getattr(maps, "diffusion", None)
    if tensor is None:
        return b * maps.adc.double()
    m = [[float(v) for v in row] for row in b_tensor]
    weight = [m[0][0], m[1][1], m[2][2], 2 * m[0][1], 2 * m[0][2], 2 * m[1][2]]
    return (tensor.new_tensor(weight).double()[:, None, None] * tensor.double()).sum(0)


def refuse_tensor(maps: Any, op: str) -> None:
    """``op`` reads the scalar ADC: maps with a diffusion tensor are refused."""
    if getattr(maps, "diffusion", None) is not None:
        raise ValueError(
            f"{op}: takes no diffusion tensor, which scan() and scan_volume() of single echoes do; "
            "give the apparent map (tissue_fibres.fibre_adc)"
        )


def slab(layers: Sequence[TissueMaps]) -> Slab:
    """The slab of equally thick ``layers``. ``slice_mm`` of every layer is that of the whole slab, for a ``scan`` (its
    voxel and noise) and for a change of the tissue; ``render_volume`` gives the thickness of one, so replace it first:
    ``slab([replace(m, slice_mm=25.0) for m in layers])``. Only a scan of a volume takes layers with their own.

    ``labels`` are those of the middle layer; ``lesion`` is the share of the layers in the lesion.
    """
    import torch

    layers = tuple(layers)
    if not layers:
        raise ValueError("slab needs at least one layer")
    first = layers[0]
    for name in ("adc_known", "field_t", "fov_mm", "slice_mm", "label_names", "oversample"):
        if len({getattr(m, name) for m in layers}) > 1:
            raise ValueError(f"slab: the layers differ in {name}")
    if any(m.r2_prime != first.r2_prime for m in layers):
        raise ValueError("slab: the layers differ in r2_prime")
    if len({(m.pd.shape, m.pd.device) for m in layers}) > 1:
        raise ValueError("slab: the layers differ in shape or device")
    if len({m.b0_hz is None for m in layers}) > 1:
        raise ValueError("slab: some layers have a b0_hz and others none")
    pd = torch.stack([m.pd for m in layers])
    total = pd.sum(0)
    full = total > 0

    def mean(name: str) -> Any:
        value = (torch.stack([getattr(m, name) for m in layers]) * pd).sum(0)
        return torch.where(full, value / torch.where(full, total, 1.0), getattr(first, name))

    given = {f.name: getattr(first, f.name) for f in fields(TissueMaps)}
    carried = () if first.b0_hz is None else ("b0_hz",)
    given |= {name: mean(name) for name in ("t1_ms", "t2_ms", "adc", "ppm", *carried)}
    given |= {
        "diffusion": None,
        "pd": total / len(layers),
        "labels": layers[len(layers) // 2].labels,
        "lesion": torch.stack([m.lesion for m in layers]).mean(0),
        "record": {**first.record, "layers": len(layers)},
    }
    return Slab(**given, layers=layers)


def whole_thickness(maps: Slab, op: str) -> float:
    """``maps.slice_mm``, refused where the layers are slices of ``render_volume`` that span another thickness."""
    n = len(maps.layers)
    z = [m.record.get("volume", {}).get("z_mm") for m in maps.layers]
    if n > 1 and None not in z and z[0] != z[-1]:
        span = abs(z[-1] - z[0]) * n / (n - 1)
        if not math.isclose(span, float(maps.slice_mm), rel_tol=1e-3):
            raise ValueError(
                f"{op}: the {n} layers of this Slab span {span:g} mm, and their slice_mm says {maps.slice_mm:g} mm "
                f"for the whole slab; make it of replace(layer, slice_mm={span:g})"
            )
    return float(maps.slice_mm)


def t2_prime_of(maps: Any, given: Any) -> Any:
    """The ``t2_prime_ms`` of a play of ``maps``, one slice ``(h, w)`` or a sequence of layers
    ``(L, h, w)``: ``given`` if there is one, else that of their ``r2_prime``, None if they have none."""
    if given is not None:
        return given
    many = isinstance(maps, (list, tuple))
    layers = list(maps) if many else [maps]
    tables = [getattr(m, "r2_prime", None) for m in layers]
    if all(t is None for t in tables):
        return None
    if any(t is None for t in tables):
        raise ValueError("some layers have an r2_prime and others none; use with_r2_prime on all")
    import torch

    seen: dict[int, Any] = {}
    for m, table in zip(layers, tables, strict=True):
        if id(m) in seen:
            continue
        per = [float(table.get(name, math.nan)) for name in m.label_names]
        rate = torch.tensor(per, dtype=torch.float32, device=m.labels.device)[m.labels.long()]
        if bool((rate.isnan() & (m.pd > 0)).any()):
            new = torch.unique(m.labels[rate.isnan() & (m.pd > 0)]).tolist()
            raise ValueError(
                f"r2_prime holds no {', '.join(m.label_names[i] for i in new)}: the maps changed "
                "since with_r2_prime"
            )
        seen[id(m)] = torch.where(rate > 0, 1e3 / rate.clamp_min(1e-9), NONE_MS)
    out = [seen[id(m)] for m in layers]
    return torch.stack(out) if many else out[0]
