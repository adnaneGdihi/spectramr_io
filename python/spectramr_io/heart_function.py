"""How well a virtual heart works, and what that does to each point of its wall.

:class:`HeartFunction` is the ``heart`` option of ``patient_twin.PatientSpec``: an ejection fraction, the
size of the cavity and of the wall, and the motion an infarct leaves its territory. The renderer
(``patient/ventricle.rs``) deforms the left ventricle accordingly; :func:`ventricle_truth` gives, on the
grid of rendered maps, the masks and the strain that belong to them, from the geometry in their record.
Everything is SIMULATED and supports no diagnostic claim.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["WALL_MOTION", "HeartFunction", "stroke_share", "ventricle_truth", "wall_radii"]

#: Contraction of an infarcted wall over that of the rest of the ventricle, by name. The names are
#: those of echocardiography; the numbers are ASSUMPTIONS within what they mean.
WALL_MOTION = {"normal": 1.0, "hypokinetic": 0.5, "akinetic": 0.0, "dyskinetic": -0.25}


@dataclass(frozen=True)
class HeartFunction:
    """The work of a heart. The defaults are the healthy heart.

    ``ejection_fraction`` of the left ventricle, a number or ``(lowest, highest)`` of a range drawn from
    the patient's seed; the whole ventricle then contracts more or less, so that it is reached with the
    infarct in place. None keeps the healthy contraction, and an infarct lowers the ejection fraction.
    ``cavity`` and ``wall`` scale the drawn radius and length of the cavity and the thickness of the
    wall. ``wall_motion`` is what an infarct leaves its territory: a name of :data:`WALL_MOTION`, a
    number from -0.5 (bulges) to 1 (normal), or ``"graded"`` by its depth; it holds at every height of the
    infarct, and beyond it the motion returns to normal. A chronic scar has
    ``scar_thickness`` of the wall's thickness. ``border_deg`` is the angle over which the motion returns
    to normal beside the infarct, and above and below it over the same length."""

    ejection_fraction: float | tuple[float, float] | None = None
    cavity: float = 1.0
    wall: float = 1.0
    wall_motion: str | float = "graded"
    scar_thickness: float = 0.6
    border_deg: float = 25.0

    def native(self) -> tuple[Any, ...]:
        """The arguments of the renderer, which checks their ranges."""
        ef, motion = self.ejection_fraction, self.wall_motion
        if ef is not None:
            pair = tuple(ef) if isinstance(ef, (tuple, list)) else (ef, ef)
            if len(pair) != 2:
                raise ValueError(f"ejection_fraction is a number or (lowest, highest), got {ef!r}")
            ef = (float(pair[0]), float(pair[1]))
        if motion == "graded":
            motion = None
        elif isinstance(motion, str):
            if motion not in WALL_MOTION:
                raise ValueError(
                    f"wall_motion {motion!r} is not 'graded', a number or one of {sorted(WALL_MOTION)}"
                )
            motion = WALL_MOTION[motion]
        return (
            ef, float(self.cavity), float(self.wall), None if motion is None else float(motion),
            float(self.scar_thickness), float(self.border_deg),
        )  # fmt: skip


def _cosine(d: Any, flat: float, taper: float) -> tuple[Any, Any]:
    """1 up to ``flat``, then a cosine to 0 over ``taper``, and its derivative."""
    import torch

    at = math.pi * ((d - flat) / taper).clamp(0, 1)
    fall, slope = 0.5 * (1 + torch.cos(at)), -0.5 * math.pi / taper * torch.sin(at)
    return torch.where(d <= flat, 1.0, fall), torch.where(d <= flat, 0.0, slope)


def _walls(heart: Mapping, when: str, angle: Any, dz: Any) -> tuple[Any, Any, Any, Any]:
    """:func:`wall_radii`, and the derivative of each by the angle."""
    import torch

    mid, half, border = heart["window"]
    off = angle - mid
    off = off - 2 * math.pi * torch.round(off / (2 * math.pi))
    dz = torch.as_tensor(dz, dtype=angle.dtype, device=angle.device)
    around, slope = _cosine(off.abs(), half, border)
    high = _cosine(dz.abs(), *heart["reach_mm"])[0]
    w, slope = around * high, slope * high * torch.sign(off)

    def shape(when: str, region: int) -> tuple[Any, Any]:
        """Radius of the cavity and section of the wall at ``dz``."""
        part = heart[when]
        ends = [(1 - (dz / end) ** 2).clamp_min(0) for end in part["half_lengths_mm"]]
        e, a = part["inner_mm"][region], part["section_mm2"][region]
        inner = e * torch.sqrt(ends[0])
        return inner, ((e * e + a) * ends[1] - inner**2).clamp_min(0)

    # The region goes its share of the way from its shape at rest to that of the healthy motion.
    (i0, a0), was = shape(when, 0), shape("rest", 1)
    i1, a1 = (
        (r + heart["wall_motion"] * (f - r)).clamp_min(0)
        for r, f in zip(was, shape(when, 1), strict=True)
    )
    inner, d_inner = i0 + w * (i1 - i0), slope * (i1 - i0)
    outer = torch.sqrt(inner**2 + a0 + w * (a1 - a0))
    d_outer = (inner * d_inner + 0.5 * slope * (a1 - a0)) / outer.clamp_min(1e-6)
    return inner, outer, d_inner, d_outer


def wall_radii(heart: Mapping, when: str, angle: Any, dz: Any) -> tuple[Any, Any]:
    """The inner and the outer radius in mm of the wall at ``angle`` (rad, from the patient's left
    towards inferior), ``dz`` mm from the centre of the ventricle, of the record ``heart`` at ``when``:
    ``"rest"`` (end-diastole) or ``"now"``. A radius is 0 beyond the ventricle's end."""
    return _walls(heart, when, angle, dz)[:2]


def stroke_share(maps: Any) -> float:
    """The volume a regular beat of the patient of ``maps`` ejects over what the same heart ejects in
    health: 1 without a :class:`HeartFunction`. The mean speed of blood in the ventricles and the great
    vessels scales with it, where no one gave the speed; that of one beat also with
    ``heart_rhythm.HeartState.stroke``. A wide ventricle can have a low ejection fraction and a share of 1."""
    return float(maps.record.get("heart", {}).get("stroke_share", 1.0))


def ventricle_truth(maps: Any) -> dict[str, Any]:
    """The left ventricle of the rendered ``maps`` of a heart with a :class:`HeartFunction`, on their
    grid and device: bool ``cavity`` and ``wall``, and, 0 outside the wall, ``thickening`` (the wall's
    thickness on the ray of each cell over that at end-diastole, less 1) and ``circumferential`` (the
    length of the arc around the ventricle through the cell over what it was at end-diastole, less 1;
    tissue keeps its share of the wall and its angle, so an arc that leaves the circle is longer).
    Papillary muscles lie in the cavity, as in clinical contours. The numbers beside them are those of
    the record: ``ejection_fraction``, ``stroke_share`` (:func:`stroke_share`), ``volume_ml``,
    ``area_mm2`` and ``contraction``."""
    import torch

    from spectramr_io.lesion_carry import cell_positions

    record = maps.record
    if (heart := record.get("heart")) is None:
        raise ValueError("ventricle_truth needs maps of PatientSpec(heart=HeartFunction(...))")
    cx, cy, cz = record["lv_centre_mm"]
    h, w = maps.pd.shape
    x = cell_positions(w, maps.fov_mm[1], maps.oversample, maps.pd) - cx
    y = cell_positions(h, maps.fov_mm[0], maps.oversample, maps.pd)[:, None] - cy
    angle, r = torch.atan2(*torch.broadcast_tensors(y, x)), torch.sqrt(x * x + y * y)
    dz = record["slice_z_mm"] - cz
    inner, outer, *turn = _walls(heart, "now", angle, dz)
    was_in, was_out, *was_turn = _walls(heart, "rest", angle, dz)
    cavity = r <= inner
    wall = (r <= outer) & ~cavity
    thick, was = outer - inner, was_out - was_in
    share = (r - inner) / thick.clamp_min(1e-6)

    def arc(radius: Any, slopes: list[Any]) -> Any:
        """Length per rad of the line of tissue that has the ``share`` of the wall inside it."""
        return torch.hypot(radius, slopes[0] + share * (slopes[1] - slopes[0]))

    length, rest = arc(r, turn), arc(was_in + share * was, was_turn)
    zero = torch.zeros_like(r)
    now = heart["now"]
    return {
        "cavity": cavity,
        "wall": wall,
        "thickening": torch.where(wall, thick / was.clamp_min(1e-6) - 1, zero),
        "circumferential": torch.where(wall, length / rest.clamp_min(1e-6) - 1, zero),
        "ejection_fraction": heart["ejection_fraction"],
        "stroke_share": heart["stroke_share"],
        "volume_ml": now["volume_ml"],
        "area_mm2": now["area_mm2"],
        "contraction": heart["beat"],
    }
