"""One body from head to pelvis, so that a field of view can cover neighbouring anatomies. SIMULATED.

The body has one frame in mm: x to the patient's left, y to the back, z to the head, and its origin on the midline in the reference slice of the
abdomen, about the first lumbar vertebra. :data:`STATIONS` says at which z the reference slice of each anatomy lies and which part of
the body it fills. Near a joint each side is stretched in plane until both have the same outline; what lies inside meets there as it is
drawn. All heights are ASSUMPTIONS for an adult of about 1.75 m. ``docs/patient-twin.md`` lists the limits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

from spectramr_io import _native, dispatch
from spectramr_io.patient_twin import PatientSpec, build_slices, launch
from spectramr_io.tissue_maps import TissueMaps

__all__ = ["PLANES", "STATIONS", "Body", "Station", "render_body"]

_OP = "connected_body.render_body"


@dataclass(frozen=True)
class Station:
    """An anatomy with its reference slice at ``at_mm`` that fills ``low_mm`` to the next station; ``reach_mm`` is how far from its reference
    slice it is drawn, beyond which its last slice goes on. ``moves`` with the breath and the heartbeat."""

    anatomy: str
    at_mm: float
    low_mm: float
    reach_mm: float
    moves: tuple[bool, bool]
    details: tuple[str, ...] = ()
    #: The part of the shared outline that the station below gives at the joint with it.
    below: float = 0.5


#: From the feet up; the last one ends at :data:`TOP_MM`.
STATIONS = (
    Station("prostate", -220.0, -300.0, 160.0, (True, False)),
    Station("abdomen", 0.0, -110.0, 160.0, (True, False)),
    Station("heart", 190.0, 90.0, 160.0, (True, True), ("atria",)),
    # The chest narrows to the neck.
    Station("neck", 380.0, 330.0, 60.0, (False, False), below=0.0),
    Station("brain", 560.0, 460.0, 100.0, (False, False), ("sinuses",)),
)
TOP_MM = 635.0
#: How far from a joint an anatomy is stretched, mm.
TAPER_MM = 60.0
#: Rows run to the back in an axial slice and to the feet in the others; columns run to the left, or to the back in a sagittal one.
PLANES = ("axial", "coronal", "sagittal")
#: The grid on which an outline is measured: cells and mm.
_CELLS, _FOV = 240, 480.0


@dataclass(frozen=True)
class Body:
    """The person ``seed``. ``parts`` holds a ``PatientSpec`` for each anatomy that is not the healthy one of the seed: with a disease, details, age
    or another option. All have the seed of the body, so that every tissue has the same values from head to pelvis at 3 T."""

    seed: int
    parts: tuple[PatientSpec, ...] = ()

    def __post_init__(self) -> None:
        known = [s.anatomy for s in STATIONS]
        for p in self.parts:
            if not isinstance(p, PatientSpec):
                raise TypeError(f"Body: parts holds PatientSpec entries, got {p!r}")
            if p.anatomy not in known:
                raise ValueError(
                    f"Body: anatomy {p.anatomy!r} has no place in the body; it has {known}"
                )
            if p.seed != self.seed:
                raise ValueError(f"Body: the {p.anatomy} has seed {p.seed}, the body {self.seed}")
            if "fatty_liver" in (p.pathology, *(d.pathology for d in p.also)):
                raise ValueError(
                    "Body: a fatty liver is two pools; render_patient draws it, a body does not"
                )
            if p.interaction is not None:
                raise ValueError("Body: interaction is not modelled in a body; leave it out")
        if len({p.anatomy for p in self.parts}) != len(self.parts):
            raise ValueError("Body: parts names an anatomy twice")

    def spec(self, station: Station) -> PatientSpec:
        """What is drawn at ``station``."""
        given = next((p for p in self.parts if p.anatomy == station.anatomy), None)
        given = given or PatientSpec(station.anatomy, "healthy", self.seed)
        more = tuple(d for d in station.details if d not in given.details)
        return replace(given, details=(*given.details, *more))


def _scenes(
    body: Body, heights: list[tuple[int, float]], field_t: float, phase: tuple
) -> list[dict]:
    """The scene of each ``(station, z)``, in that order."""
    out: list[dict] = [{}] * len(heights)
    for k, station in enumerate(STATIONS):
        mine = [i for i, (s, _) in enumerate(heights) if s == k]
        if not mine:
            continue
        own = tuple(p if m else 0.0 for p, m in zip(phase, station.moves, strict=True))
        far = station.reach_mm
        at = [min(max(heights[i][1] - station.at_mm, -far), far) for i in mine]
        built, _ = build_slices(
            body.spec(station),
            1,
            (1.0, 1.0),
            field_t,
            1,
            [{"z_mm": z, "phase": own} for z in at],
            op=_OP,
        )
        for i, one in zip(mine, built, strict=True):
            out[i] = one
    return out


def _outlines(body: Body, field_t: float, phase: tuple) -> dict[tuple[int, int], tuple[float, ...]]:
    """``(x low, x high, y low, y high)`` of the skin at each joint, by ``(joint, station)``. Measured on the host for every device."""
    import torch

    keys = [(j, s) for j in range(1, len(STATIONS)) for s in (j - 1, j)]
    step = _FOV / _CELLS
    grid = {"cells": (_CELLS, _CELLS), "step": (step, step), "origin": (-_FOV / 2, -_FOV / 2)}
    scenes = _scenes(body, [(s, STATIONS[j].low_mm) for j, s in keys], field_t, phase)
    labels = launch([{**one, **grid} for one in scenes], torch.device("cpu"))[1]
    out = {}
    for key, one in zip(keys, labels != 0, strict=True):
        ends = []
        for axis in (0, 1):
            held = one.any(axis).nonzero()[:, 0].tolist()
            ends += [held[0] * step - _FOV / 2, (held[-1] + 1) * step - _FOV / 2]
        out[key] = tuple(ends)
    return out


def _affine(outlines: dict, station: int, z: float) -> tuple[float, float, float, float]:
    """``(sx, tx, sy, ty)``: the point ``p`` of the body at the height ``z`` is ``s p + t`` in the anatomy."""
    out = (1.0, 0.0, 1.0, 0.0)
    for joint in (station, station + 1):
        if (joint, station) not in outlines:
            continue
        near = 1.0 - abs(z - STATIONS[joint].low_mm) / TAPER_MM
        if near <= 0:
            continue
        share = STATIONS[joint].below
        lower, upper, own = (outlines[joint, s] for s in (joint - 1, joint, station))
        full: list[float] = []
        for i in (0, 2):
            a, b = (
                share * lo + (1 - share) * up
                for lo, up in zip(lower[i : i + 2], upper[i : i + 2], strict=True)
            )
            scale = (own[i + 1] - own[i]) / (b - a)
            full += [scale, own[i] - scale * a]
        # Smooth at both ends of the taper.
        w = near * near * (3 - 2 * near)
        (sx, tx, sy, ty), (fx, ux, fy, uy) = out, full
        out = (sx + w * (fx - sx), tx + w * (ux - tx), sy + w * (fy - sy), ty + w * (uy - ty))
    return out


def _axis(n: int, fov: float, oversample: int) -> tuple[int, float, float]:
    """Cells, their size, and the low edge of the first, as a patient's grid has them."""
    d = fov / n
    return n * oversample, d / oversample, -(n // 2 + 0.5) * d


def render_body(
    body: Body,
    *,
    matrix: int | tuple[int, int],
    fov_mm: float | tuple[float, float],
    field_t: float,
    plane: str = "coronal",
    centre_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    slices: int = 1,
    slice_mm: float = 5.0,
    device: Any = "cpu",
    oversample: int = 2,
    phase: tuple[float, float] = (0.0, 0.0),
) -> tuple[TissueMaps, ...]:
    """``slices`` maps of the body in ``plane`` (:data:`PLANES`), ``slice_mm`` apart, slice ``slices // 2`` through ``centre_mm`` ``(x, y, z)`` of
    the body's frame. ``matrix`` and ``fov_mm`` are a number or ``(rows, columns)``; ``phase`` is ``(breath, beat)``. Above the head and below
    the pelvis there is nothing. ``record["stations"]`` holds the record of each anatomy that the field of view cuts, in the frame of that anatomy."""
    import torch

    dev = dispatch.device_of(device=device, op=_OP)
    if not isinstance(body, Body):
        raise TypeError(f"render_body: body is a Body, got {body!r}")
    if plane not in PLANES:
        raise ValueError(f"render_body: plane {plane!r} is not one of {list(PLANES)}")
    pair = lambda v: tuple(v) if isinstance(v, (tuple, list)) else (v, v)  # noqa: E731
    (h, w), (fh, fw) = (int(v) for v in pair(matrix)), (float(v) for v in pair(fov_mm))
    fov = (fh, fw)
    if min(h, w, slices, oversample) < 1 or not min(*fov, slice_mm) > 0:
        raise ValueError(
            "render_body: matrix, fov_mm, slices, slice_mm and oversample must be positive"
        )
    if not all(math.isfinite(v) for v in centre_mm):
        raise ValueError(f"render_body: centre_mm must be finite, got {centre_mm}")
    (rows, dr, r0), (cols, dc, c0) = _axis(h, fov[0], oversample), _axis(w, fov[1], oversample)
    stack = [(i - slices // 2) * float(slice_mm) for i in range(slices)]
    x, y, z = (float(v) for v in centre_mm)
    outlines = _outlines(body, field_t, phase)
    # One scene per height: a whole slice when axial, else one line of every slice.
    if plane == "axial":
        heights = [z + s for s in stack]
        lines = [((rows, cols), (dr, dc), (y + r0, x + c0))]
    else:
        heights = [z - (r0 + (i + 0.5) * dr) for i in range(rows)]
        cut = [(y if plane == "coronal" else x) + s for s in stack]
        size = 1e-3
        lines = (
            [((1, cols), (size, dc), (at - size / 2, x + c0)) for at in cut] if plane == "coronal"
            else [((cols, 1), (dc, size), (y + c0, at - size / 2)) for at in cut]
        )  # fmt: skip
    where = [
        (max((k for k, s in enumerate(STATIONS) if s.low_mm <= at), default=0), at)
        for at in heights
    ]
    inside = [STATIONS[0].low_mm <= at <= TOP_MM for at in heights]
    scenes = _scenes(body, where, field_t, phase)
    records = {
        STATIONS[k].anatomy: one["record"]
        for (k, _), one, on in zip(where, scenes, inside, strict=True)
        if on
    }
    affine = [_affine(outlines, k, at) for k, at in where]

    def placed(line: tuple) -> list[dict]:
        cells, step, (oy, ox) = line
        return [
            {
                **one,
                "cells": cells,
                "step": (step[0] * sy, step[1] * sx),
                "origin": (oy * sy + ty, ox * sx + tx),
            }
            for one, (sx, tx, sy, ty) in zip(scenes, affine, strict=True)
        ]

    empty = torch.tensor([not on for on in inside], device=dev)
    slabs = []
    for line in lines:
        maps, labels = launch(placed(line), dev)
        # Nothing is what lies outside the skin, whose T1 and T2 of 1 ms only keep a formula finite.
        air = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0], device=dev).reshape(1, 6, 1, 1)
        maps = torch.where(empty.reshape(-1, 1, 1, 1), air, maps)
        labels = labels.masked_fill(empty.reshape(-1, 1, 1), 0)
        slabs.append((maps, labels))
    if plane == "axial":
        slabs = list(zip(*slabs[0], strict=True))
    else:
        slabs = [(m.flatten(2).movedim(0, 1), a.flatten(1)) for m, a in slabs]
    record = {
        "simulated": "SIMULATED", "anatomy": "connected_body", "seed": int(body.seed), "plane": plane,
        "centre_mm": [x, y, z], "frame": "x left, y back, z head; origin at the reference slice of the abdomen",
        "heights": "assumption", "stations": records,
    }  # fmt: skip
    names = tuple(_native.patient_labels())
    out = []
    for index, (maps, labels) in enumerate(slabs):
        t1, t2, pd, adc, ppm, lesion = (m.contiguous() for m in maps.unbind(0))
        out.append(TissueMaps(
            t1_ms=t1, t2_ms=t2, pd=pd, adc=adc, ppm=ppm, labels=labels.contiguous(), lesion=lesion, adc_known=True,
            field_t=float(field_t), fov_mm=fov, slice_mm=float(slice_mm), label_names=names, oversample=oversample,
            record={**record, "volume": {"index": index, "slices": slices, "offset_mm": stack[index]}},
        ))  # fmt: skip
    return tuple(out)
