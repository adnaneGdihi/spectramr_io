"""A thorax or an abdomen in thin layers, and the volume flow through the sections of a net, for the tests of the aorta."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
from spectramr_io import patient_twin as pt
from spectramr_io.patient_volume import render_volume


@lru_cache(maxsize=2)
def body(anatomy: str = "thorax", seed: int = 1, step: float = 2.5, slices: int = 121, fov: float = 420.0, device: str = "cpu") -> tuple:
    """Cubic cells of ``step`` mm, one to a pixel, about the reference slice."""
    spec = pt.PatientSpec(anatomy, "healthy", seed)
    return render_volume(
        spec, matrix=round(fov / step), fov_mm=fov, slices=slices, slice_mm=step, field_t=3.0, oversample=1, device=device,
    )


def through(flow: Any, part: str, places: Any) -> np.ndarray:
    """What crosses each of ``places`` along ``part`` over the flow of the reference part: the faces between a cell before the
    place and one behind it."""
    cells, own = flow.cells, flow.cells.part == list(flow.net.parts).index(part)
    face = math.prod(flow.size_mm) / flow.speed.new_tensor(flow.size_mm)
    out = flow.speed * flow.speed.new_tensor([-1.0, 1.0])[:, None] * face[:, None, None]
    rows = []
    for s in places:
        past = cells.along_mm >= s
        across = (flow.next >= 0) & own & ~past & own[flow.next] & past[flow.next]
        rows.append(float((out * across).sum()) / flow.reference_mm2)
    return np.array(rows)


def divergence(flow: Any) -> Any:
    """What leaves each cell a second over its volume, per unit of speed on the reference axis."""
    size = flow.speed.new_tensor(flow.size_mm)
    return ((flow.speed[:, 1] - flow.speed[:, 0]) / size[:, None]).sum(0)
