"""One body from head to pelvis, so that a field of view can cover neighbouring anatomies. SIMULATED.

The body has one frame in mm: x to the patient's left, y to the back, z to the head, and its origin on the midline in the reference slice of the
abdomen, about the first lumbar vertebra. :data:`STATIONS` says at which z the reference slice of each anatomy lies and which part of
the body it fills. Near a joint each side is stretched in plane until skin, spinal canal, aorta and windpipe meet (``body_joints``); the rest meets
there as it is drawn. The ribs, the lungs and the diaphragm are those of the thorax, and all that lies under the diaphragm is that of the abdomen,
also above their joint. All heights are ASSUMPTIONS for an adult of about 1.75 m. ``docs/patient-twin.md`` lists the limits.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

from spectramr_io import _native, body_joints, dispatch
from spectramr_io.aorta_anatomy import STEP_MM
from spectramr_io.body_chest import vessels_in_body
from spectramr_io.body_joints import Joint, Warp
from spectramr_io.patient_twin import PatientSpec, _pair, build_slices, launch
from spectramr_io.tissue_maps import TissueMaps

__all__ = ["INSTEAD", "PLANES", "STATIONS", "Body", "Station", "render_body"]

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
    #: How far from that joint both are stretched, and what meets there beside the skin, from front to back.
    taper_mm: float = 60.0
    meets: tuple[str, ...] = ("canal",)
    #: How far behind the frame of the body the anatomy lies.
    back_mm: float = 0.0


_SHAPE = ("true_shape",)
_JOINED = (*_SHAPE, "joined")
#: What a ``joined`` thorax holds under its diaphragm, where the abdomen goes in.
_BELLY = "liver"
#: Where a prostate lies below the abdomen, a uterus above that prostate, and the lower end of the thorax: what the scenes are drawn for.
_PROSTATE_MM, _UTERUS_MM, _CHEST_MM = _native.patient_body_heights()
#: From the feet up; the last one ends at :data:`TOP_MM`.
STATIONS = (
    Station("prostate", -_PROSTATE_MM, -300.0, 160.0, (True, False), _JOINED),
    Station("abdomen", 0.0, -110.0, 160.0, (True, False), _JOINED),
    # Below the last rib; the skin there is that of the abdomen.
    Station("thorax", STEP_MM, _CHEST_MM, 160.0, (True, True), _JOINED[1:], 1.0, 100.0, ("aorta", "canal")),
    # The shoulders narrow to the neck above the arch of the aorta.
    Station("neck", 380.0, 340.0, 60.0, (False, False), _SHAPE, 0.0, 40.0, ("airway", "canal"), 45.0),
    Station("brain", 560.0, 460.0, 100.0, (False, False), ("sinuses",), back_mm=45.0),
)  # fmt: skip
#: What a part may put in the place of another: a ``heart`` has work, infarcts and coronary arteries, which a ``thorax`` lacks, and a body
#: with a ``female_pelvis`` is that of a woman. Both pelves lie in one frame of bones, whose heights count from the middle of a prostate.
INSTEAD = {
    "heart": ("thorax", Station("heart", STEP_MM, 90.0, 160.0, (True, True), ("atria",))),
    "female_pelvis": ("prostate", Station("female_pelvis", _UTERUS_MM - _PROSTATE_MM, -300.0, 160.0, (True, False), _JOINED[1:])),
}
TOP_MM = 635.0
#: Rows run to the back in an axial slice and to the feet in the others; columns run to the left, or to the back in a sagittal one.
PLANES = ("axial", "coronal", "sagittal")


@dataclass(frozen=True)
class Body:
    """The person ``seed``. ``parts`` holds a ``PatientSpec`` for each anatomy that is not the healthy one of the seed: with a disease, details, age
    or another option. All have the seed of the body, so that every tissue has the same values from head to pelvis at 3 T. A ``heart`` takes the
    place of the ``thorax`` and a ``female_pelvis`` that of the ``prostate`` (:data:`INSTEAD`)."""

    seed: int
    parts: tuple[PatientSpec, ...] = ()

    def __post_init__(self) -> None:
        known = [s.anatomy for s in STATIONS] + list(INSTEAD)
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
        for name, (other, _) in INSTEAD.items():
            if {name, other} <= {p.anatomy for p in self.parts}:
                raise ValueError(f"Body: {name!r} takes the place of {other!r}; name one of them")

    def __hash__(self) -> int:
        # The written form: a part may hold a list, which has no hash of its own and may change.
        return hash(repr(self))

    @property
    def stations(self) -> tuple[Station, ...]:
        """The stations of this body, from the feet up."""
        given = {p.anatomy for p in self.parts}
        other = {o: s for n, (o, s) in INSTEAD.items() if n in given}
        own = tuple(other.get(s.anatomy, s) for s in STATIONS)
        if any(s.anatomy == "thorax" for s in own):
            return own
        # Without a thorax the abdomen has ribs and lungs of its own, and ends as it is drawn alone.
        return tuple(replace(s, details=tuple(d for d in s.details if d != "joined")) for s in own)

    def spec(self, station: Station) -> PatientSpec:
        """What is drawn at ``station``."""
        given = next((p for p in self.parts if p.anatomy == station.anatomy), None)
        given = given or PatientSpec(station.anatomy, "healthy", self.seed)
        more = tuple(d for d in station.details if d not in given.details)
        return replace(given, details=(*given.details, *more))


def _scenes(
    body: Body, heights: list[tuple[int, float]], field_t: float, phases: Sequence[tuple]
) -> list[dict]:
    """The scene of each ``(station, z)``, in that order; ``phases`` are those of the stations."""
    out: list[dict] = [{}] * len(heights)
    for k, station in enumerate(body.stations):
        mine = [i for i, (s, _) in enumerate(heights) if s == k]
        if not mine:
            continue
        far = station.reach_mm
        at = [min(max(heights[i][1] - station.at_mm, -far), far) for i in mine]
        slices = [{"z_mm": z, "phase": phases[k]} for z in at]
        built, _ = build_slices(body.spec(station), 1, (1.0, 1.0), field_t, 1, slices, op=_OP)
        for i, one in zip(mine, built, strict=True):
            out[i] = one
    return out


def _phases(body: Body, field_t: float, phase: tuple[float, float]) -> list[tuple[float, float]]:
    """The phase of each station. Every anatomy draws a depth of breath of its own; a body breathes as deep as the least of them, or
    liver and diaphragm would step at a joint."""
    own = [
        (phase[0] if s.moves[0] else 0.0, phase[1] if s.moves[1] else 0.0) for s in body.stations
    ]
    if not phase[0]:
        return own
    rest = _scenes(
        body, [(k, s.at_mm) for k, s in enumerate(body.stations)], field_t, [(0.0, 0.0)] * len(own)
    )
    deep = [one["record"].get("breathing_mm") for one in rest]
    least = min(d for d, s in zip(deep, body.stations, strict=True) if s.moves[0])
    return [(b * least / d if b else 0.0, beat) for (b, beat), d in zip(own, deep, strict=True)]


@lru_cache(maxsize=64)
def _joints(body: Body, field_t: float, phases: tuple[tuple[float, float], ...]) -> list[Joint]:
    """The joint of each station with the one below, from the second on. Measured on the host for every device, once for a body and phase."""
    import torch

    stations = body.stations
    keys = [(s, stations[j].low_mm) for j in range(1, len(stations)) for s in (j - 1, j)]
    cells, fov = body_joints.CELLS, body_joints.FOV
    step = fov / cells
    grid = {"cells": (cells, cells), "step": (step, step), "origin": (-fov / 2, -fov / 2)}
    scenes = _scenes(body, keys, field_t, phases)
    labels = launch([{**one, **grid} for one in scenes], torch.device("cpu"))[1]
    code = tuple(_native.patient_labels()).index
    seen = [body_joints.measure(one, code) for one in labels]
    return [
        body_joints.joint(
            s.low_mm,
            s.taper_mm,
            s.below,
            s.meets,
            seen[2 * i],
            seen[2 * i + 1],
            (stations[i].back_mm, s.back_mm),
        )
        for i, s in enumerate(stations[1:])
    ]


def _warp(joints: Sequence[Joint], station: int, z: float) -> Warp | None:
    """The stretch of ``station`` at ``z``, that of the joint above it or below it, whichever is near."""
    sides = [(joints[station - 1], 1)] if station else []
    sides += [(joints[station], 0)] if station < len(joints) else []
    near, side = min(sides, key=lambda js: abs(js[0].z - z))
    return near.warp(side, z)


def _belly(
    body: Body, chest: int | None, where: Sequence[tuple[int, float]], scenes: Sequence[dict], joints: Sequence[Joint], field_t: float, phases: Sequence[tuple]
) -> tuple[list[int], list[dict], list[Warp]]:  # fmt: skip
    """Which of the slices ``where`` cut the thorax, station ``chest``, under the top of its diaphragm, and the abdomen there with its stretch."""
    if chest is None:
        return [], [], []
    at = body.stations[chest].at_mm
    on = [
        i for i, (s, z) in enumerate(where) if s == chest and z - at < max(scenes[i]["record"]["diaphragm_top_mm"])
    ]  # fmt: skip
    heights = [where[i][1] for i in on]
    return on, _scenes(body, [(chest - 1, z) for z in heights], field_t, phases), [joints[chest - 1].carried(z) for z in heights]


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
    the body's frame. ``matrix`` and ``fov_mm`` are a number or ``(rows, columns)``; ``phase`` is ``(breath, beat)``, each from 0
    to 1: how full the lungs are, and how contracted the heart is (``heart_rhythm.contraction`` gives it at a time of the beat). Above the head and below
    the pelvis there is nothing. ``record["stations"]`` holds the record of each anatomy that the field of view cuts, in the frame of that anatomy, and
    ``record["thorax"]`` the great vessels of the chest in that of the body; ``body_chest`` takes nets into it."""
    import torch

    dev = dispatch.device_of(device=device, op=_OP)
    if not isinstance(body, Body):
        raise TypeError(f"render_body: body is a Body, got {body!r}")
    if plane not in PLANES:
        raise ValueError(f"render_body: plane {plane!r} is not one of {list(PLANES)}")
    (h, w), fov = _pair(matrix, int), _pair(fov_mm, float)
    if min(h, w, slices, oversample) < 1 or not min(*fov, slice_mm) > 0:
        raise ValueError(
            "render_body: matrix, fov_mm, slices, slice_mm and oversample must be positive"
        )
    if not all(math.isfinite(v) for v in centre_mm):
        raise ValueError(f"render_body: centre_mm must be finite, got {centre_mm}")
    (rows, dr, r0), (cols, dc, c0) = _axis(h, fov[0], oversample), _axis(w, fov[1], oversample)
    stack = [(i - slices // 2) * float(slice_mm) for i in range(slices)]
    x, y, z = (float(v) for v in centre_mm)
    stations = body.stations
    phases = _phases(body, field_t, phase)
    joints = _joints(body, field_t, tuple(phases))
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
        (max((k for k, s in enumerate(stations) if s.low_mm <= at), default=0), at)
        for at in heights
    ]
    inside = [stations[0].low_mm <= at <= TOP_MM for at in heights]
    scenes = _scenes(body, where, field_t, phases)
    seen = zip(where, scenes, inside, strict=True)
    records = {stations[k].anatomy: one["record"] for (k, _), one, on in seen if on}
    chest = next((k for k, s in enumerate(stations) if s.anatomy == "thorax"), None)
    held, organs, carried = _belly(body, chest, where, scenes, joints, field_t, phases)
    if chest and held:
        records.setdefault(stations[chest - 1].anatomy, organs[0]["record"])
    warps = [_warp(joints, k, at) for k, at in where]
    backs = [stations[k].back_mm for k, _ in where]
    empty = torch.tensor([not on for on in inside], device=dev)
    belly = _native.patient_labels().index(_BELLY)
    slabs = []
    for line in lines:
        maps, labels = body_joints.sampled(scenes, warps, backs, line, dev)
        if held:
            body_joints.put_in(maps, labels, held, belly, organs, carried, line)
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
        "heights": "assumption", "joints": [j.record() for j in joints], "stations": records,
    }  # fmt: skip
    if chest and "thorax" in records:
        k = chest
        at = stations[k].at_mm
        record["thorax"] = {
            "at_mm": at, "fills_mm": [stations[k].low_mm, stations[k + 1].low_mm],
            "trunk_mm": [stations[k - 1].low_mm, stations[k + 1].low_mm],
            "great_vessels": vessels_in_body(records["thorax"], at, lambda z: _warp(joints, k, z)),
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
