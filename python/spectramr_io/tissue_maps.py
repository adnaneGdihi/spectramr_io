"""The object a scanner images: tissue maps of one slice. Neutral between the two twins, which
both import this module; it imports neither."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from typing import Any

__all__ = ["Slab", "TissueMaps", "slab"]


@dataclass(frozen=True)
class TissueMaps:
    """Maps ``(ny * oversample, nx * oversample)`` on one device, axes ``(y, x)``.

    ``t1_ms``, ``t2_ms`` in ms; ``pd`` relative to CSF; ``adc`` in mm^2/s (all zero, and
    meaningless, when ``adc_known`` is false); ``ppm`` the chemical shift; ``labels`` uint8
    indexing ``label_names``; ``lesion`` 1 inside a lesion. ``fov_mm`` is ``(y, x)``. ``flow``
    (a ``blood_flow.BloodFlow`` or ``velocity_field.VelocityField``) makes blood move; None: rests.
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


@dataclass(frozen=True)
class Slab(TissueMaps):
    """A thick slice of several thin ``layers``. The maps are the averages through the slice, with
    PD as weight; ``scan`` adds the signals of the layers instead, as a voxel does."""

    layers: tuple[TissueMaps, ...] = ()


def slab(layers: Sequence[TissueMaps]) -> Slab:
    """The slab of equally thick ``layers``, whose ``slice_mm`` is that of the whole slab.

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
    if len({(m.pd.shape, m.pd.device) for m in layers}) > 1:
        raise ValueError("slab: the layers differ in shape or device")
    pd = torch.stack([m.pd for m in layers])
    total = pd.sum(0)
    full = total > 0

    def mean(name: str) -> Any:
        value = (torch.stack([getattr(m, name) for m in layers]) * pd).sum(0)
        return torch.where(full, value / torch.where(full, total, 1.0), getattr(first, name))

    given = {f.name: getattr(first, f.name) for f in fields(TissueMaps)}
    given |= {name: mean(name) for name in ("t1_ms", "t2_ms", "adc", "ppm")}
    given |= {
        "pd": total / len(layers),
        "labels": layers[len(layers) // 2].labels,
        "lesion": torch.stack([m.lesion for m in layers]).mean(0),
        "record": {**first.record, "layers": len(layers)},
    }
    return Slab(**given, layers=layers)
