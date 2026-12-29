"""A virtual patient as a stack of slices: one anatomy, with lesions that are bodies in 3-D.

Every patient is SIMULATED. The slices are point samples (no slice profile); the drawn anatomy is a
head around the lateral ventricles, a joint, or a trunk, a spine or a neck whose outline does not change
along its axis; every range of it is an assumption.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from spectramr_io.patient_twin import PatientSpec, render_slices
from spectramr_io.tissue_maps import TissueMaps

__all__ = ["render_volume"]


def render_volume(
    spec: PatientSpec,
    *,
    matrix: int | tuple[int, int],
    fov_mm: float | tuple[float, float],
    slices: int,
    slice_mm: float,
    field_t: float,
    device: Any = "cpu",
    oversample: int = 2,
    phase: tuple[float, float] = (0.0, 0.0),
    offset: int = 0,
) -> tuple[TissueMaps, ...]:
    """``slices`` maps ``slice_mm`` apart, inferior first (knee: medial-lateral).

    Slice ``slices // 2`` is at the reference height and equals ``render_patient`` of ``spec``. The
    volume reaches at most 60 mm (brain, neck, shoulder; 100 for a brain with the detail ``sinuses``), 30 mm (knee),
    260 mm (fetus) or 160 mm (the others) from it.
    ``phase`` is that of ``render_patient``. ``offset`` moves the whole stack that many slices up
    from the reference height.
    """
    if not isinstance(slices, int) or slices < 1:
        raise ValueError(f"render_volume: slices must be a positive int, got {slices!r}")
    if not slice_mm > 0:
        raise ValueError(f"render_volume: slice_mm must be positive, got {slice_mm}")
    heights = [(index - slices // 2 + int(offset)) * float(slice_mm) for index in range(slices)]
    stack = render_slices(
        spec, matrix, fov_mm, field_t, oversample, device,
        [{"z_mm": z, "phase": phase} for z in heights], op="patient_volume.render_volume",
    )  # fmt: skip
    out = []
    for index, (z, maps) in enumerate(zip(heights, stack, strict=True)):
        record = {**maps.record, "volume": {"index": index, "slices": slices, "z_mm": z}}
        out.append(replace(maps, slice_mm=float(slice_mm), record=record))
    return tuple(out)
