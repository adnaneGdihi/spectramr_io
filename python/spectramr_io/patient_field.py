"""The off-resonance that the patient makes, as opposed to that of the magnet. SIMULATED.

``ScannerCondition.b0_hz`` stays where it is when the patient moves: it is the field of the magnet and of its
shim. The field of the susceptibility of a head or a body goes with the tissue that makes it.
:func:`carry_b0` gives it to the maps, as ``TissueMaps.b0_hz``, and every play and scan takes it along into
every pose. At rest it is the same as that of the scanner, within rounding. It is no part of the
chemical shift ``ppm``, by which fat is told from water.

ASSUMPTION: the field turns with the patient. That is exact for shifts and for turns about the static field. After a
turn about another axis the tissue lies otherwise in the static field and its own field changes, which is left out.
Tissue that a growing lesion pushes aside (``tissue_ops.displace``) leaves the field at its place: air and bone,
which make most of it, do not move.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

__all__ = ["carry_b0"]


def carry_b0(maps: Any, b0_hz: Any) -> Any:
    """``maps`` whose tissue makes the off-resonance ``b0_hz`` (Hz, a number or a tensor on the object grid),
    in place of any that it made before. ``maps`` is a ``TissueMaps``, a ``Slab`` or a sequence of layers,
    for which ``b0_hz`` may be ``(layer, h, w)``."""
    layers = getattr(maps, "layers", None) or (maps if isinstance(maps, Sequence) else None)
    if layers is None:
        return _carrying(maps, b0_hz)
    each = b0_hz if getattr(b0_hz, "ndim", 0) == 3 else [b0_hz] * len(layers)
    if len(each) != len(layers):
        raise ValueError(f"carry_b0: {len(each)} fields for {len(layers)} layers")
    carrying = tuple(_carrying(m, f) for m, f in zip(layers, each, strict=True))
    if isinstance(maps, Sequence):
        return carrying
    from spectramr_io.tissue_maps import slab

    return replace(maps, b0_hz=slab(carrying).b0_hz, layers=carrying)


def _carrying(maps: Any, b0_hz: Any) -> Any:
    import torch

    field = torch.as_tensor(b0_hz, device=maps.ppm.device).to(maps.ppm)
    if field.ndim and field.shape != maps.ppm.shape:
        raise ValueError(
            f"carry_b0: b0_hz must be a number or of shape {tuple(maps.ppm.shape)}, got {tuple(field.shape)}"
        )
    return replace(maps, b0_hz=field.expand(maps.ppm.shape).contiguous())
