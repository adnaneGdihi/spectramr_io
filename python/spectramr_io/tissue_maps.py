"""The object a scanner images: tissue maps of one slice. Neutral between the two twins, which
both import this module; it imports neither."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["TissueMaps"]


@dataclass(frozen=True)
class TissueMaps:
    """Maps ``(ny * oversample, nx * oversample)`` on one device, axes ``(y, x)``.

    ``t1_ms``, ``t2_ms`` in ms; ``pd`` relative to CSF; ``adc`` in mm^2/s (all zero, and
    meaningless, when ``adc_known`` is false); ``ppm`` the chemical shift; ``labels`` uint8
    indexing ``label_names``; ``lesion`` 1 inside a lesion. ``fov_mm`` is ``(y, x)``.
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
