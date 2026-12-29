"""Velocity fields for the vessels and chambers of the patient twin. SIMULATED: every speed, shape
of the waveform, direction and vessel position here is an ASSUMPTION, none of them measured.

:func:`vessel_velocity` finds the connected regions of blood in the maps, names each by its place in
the anatomy and fills it with a profile across the lumen (from the distance to the wall), a
direction and a waveform over the beat (``VelocityField.record`` states what was used).
:func:`add_cerebral_vessels` labels a few large vessels in a brain, which has none of its own.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from spectramr_io.patient_motion import END_SYSTOLE, FILLED, Heartbeat
from spectramr_io.turbulence import Turbulence
from spectramr_io.velocity_field import VelocityField

__all__ = ["VESSELS", "Jet", "Vessel", "add_cerebral_vessels", "vessel_velocity", "waveform"]

#: Share of a beat that is systole.
_SYSTOLE = END_SYSTOLE
#: Shapes of the speed over a beat.
SHAPES = ("pulse", "triphasic", "pump", "wave")


@dataclass(frozen=True)
class Vessel:
    """Peak speeds on the axis in systole and diastole (cm/s), the direction ``(x, y, z)`` and the
    shape of the beat: ``pulse`` (a half sine over diastole's level in systole), ``triphasic`` (a pulse
    followed by a half sine down to ``-reversal_cm_s`` until the share ``FILLED`` of the beat: blood that
    turns round, as below the renal arteries at rest) or ``pump`` (out in systole, back in diastole: a
    chamber). A negative ``diastolic_cm_s`` of a pulse is blood that runs back all through diastole.
    ``wave`` is a waveform of the caller's own: ``wave`` holds its values at equal steps from the R wave on over one
    beat, straight in between, as shares of the way from the diastolic speed (0) to the systolic one (1, the largest)."""

    systolic_cm_s: float
    diastolic_cm_s: float
    direction: tuple[float, float, float]
    shape: str = "pulse"
    reversal_cm_s: float = 0.0
    wave: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if (self.shape == "wave") != bool(len(self.wave)):
            raise ValueError(
                "a Vessel of shape 'wave' needs its wave, and no other shape takes one"
            )
        if len(self.wave):
            own = tuple(float(v) for v in self.wave)
            if len(own) < 2 or not all(map(math.isfinite, own)) or max(own) != 1.0:
                raise ValueError(
                    f"the wave of a Vessel needs two or more finite values, the largest 1, got {own}"
                )
            object.__setattr__(self, "wave", own)
        if self.shape not in SHAPES:
            raise ValueError(f"unknown shape {self.shape!r} of a Vessel; known: {list(SHAPES)}")
        speeds = (self.systolic_cm_s, self.diastolic_cm_s, self.reversal_cm_s)
        if not all(math.isfinite(v) for v in speeds) or self.reversal_cm_s < 0:
            raise ValueError(f"a Vessel needs finite speeds and reversal_cm_s >= 0, got {speeds}")
        if self.reversal_cm_s and self.shape != "triphasic":
            raise ValueError(f"reversal_cm_s is of a 'triphasic' Vessel, not of {self.shape!r}")


#: ASSUMPTIONS, by the name a region gets.
VESSELS = {
    "aorta": Vessel(100.0, 15.0, (0, 0, -1)),
    "vena_cava": Vessel(30.0, 20.0, (0, 0, 1)),
    "liver_vein": Vessel(20.0, 18.0, (0, 0, 1)),
    "left_ventricle": Vessel(80.0, 50.0, (0, 0, 1), "pump"),
    "right_ventricle": Vessel(60.0, 40.0, (0, 0, 1), "pump"),
    "middle_cerebral_left": Vessel(80.0, 35.0, (1, 0, 0)),
    "middle_cerebral_right": Vessel(80.0, 35.0, (-1, 0, 0)),
    "anterior_cerebral": Vessel(60.0, 25.0, (0, 0, 1)),
    "sagittal_sinus": Vessel(20.0, 15.0, (0, 0, -1)),
    "circle_of_willis": Vessel(79.0, 38.6, (0, 0, 1)),
    "common_carotid": Vessel(124.0, 38.0, (0, 0, 1)),
    "carotid_left": Vessel(124.0, 38.0, (0, 0, 1)),
    "carotid_right": Vessel(124.0, 38.0, (0, 0, 1)),
    "jugular_left": Vessel(30.0, 20.0, (0, 0, -1)),
    "jugular_right": Vessel(30.0, 20.0, (0, 0, -1)),
}


#: Vessels whose flow a weak heart leaves as it is: the brain holds its own. ASSUMPTION for a moderately weak
#: heart; in advanced failure, with an ejection fraction of at most 35 %, the flow to the brain was 19 % less than
#: in health (Choi 2006, doi:10.1016/j.amjcard.2005.11.059). A single weak beat acts on them too.
AUTOREGULATED = frozenset({
    "middle_cerebral_left", "middle_cerebral_right", "anterior_cerebral", "sagittal_sinus", "circle_of_willis",
})  # fmt: skip


@dataclass(frozen=True)
class Jet:
    """A stenosis of ``vessel``: the flow passes a core of radius ``(1 - narrowing) R`` about the
    axis and rests between it and the wall (the slow region). ``peak_cm_s`` is the systolic speed
    on the axis; None: that of the vessel over ``(1 - narrowing)^2`` (the same volume flow). The
    lumen of the maps is not narrowed.

    A slice is at the throat. In a slab (``vessel_volume``) the core narrows to it over ``length_mm``
    in all, about ``centre_mm``: the height z of a vessel through the layers (None: the reference
    layer) or the way along a painted path (None: its middle)."""

    vessel: str
    narrowing: float
    peak_cm_s: float | None = None
    centre_mm: float | None = None
    length_mm: float = 30.0

    def __post_init__(self) -> None:
        if not 0 < self.narrowing < 0.95:
            raise ValueError(f"Jet narrowing must be in (0, 0.95), got {self.narrowing}")
        if self.peak_cm_s is not None and not self.peak_cm_s > 0:
            raise ValueError(f"Jet peak_cm_s must be positive, got {self.peak_cm_s}")
        if not (math.isfinite(self.length_mm) and self.length_mm > 0):
            raise ValueError(f"Jet length_mm must be positive, got {self.length_mm}")
        if self.centre_mm is not None and not math.isfinite(self.centre_mm):
            raise ValueError(f"Jet centre_mm must be finite, got {self.centre_mm}")

    def scale(self, distance_mm: Any) -> tuple[Any, Any]:
        """The radius of the core over that of the vessel ``distance_mm`` from the throat, a squared
        cosine, and its slope per mm."""
        u = np.clip(np.asarray(distance_mm, dtype=np.float64) * 2 / self.length_mm, -1.0, 1.0)
        rho = 1.0 - self.narrowing * np.cos(math.pi * u / 2) ** 2
        return rho, self.narrowing * math.pi / self.length_mm * np.sin(math.pi * u)


def waveform(vessel: Vessel, share: float) -> float:
    """The speed on the axis in cm/s at ``share`` of the beat; negative: against the direction."""
    if vessel.shape == "wave":
        at = share % 1.0 * len(vessel.wave)
        first = int(at) % len(vessel.wave)
        low, high = vessel.wave[first], vessel.wave[(first + 1) % len(vessel.wave)]
        level = low + (at - int(at)) * (high - low)
        return vessel.diastolic_cm_s + (vessel.systolic_cm_s - vessel.diastolic_cm_s) * level
    if share < _SYSTOLE:
        bump = math.sin(math.pi * share / _SYSTOLE)
        if vessel.shape == "pump":
            return vessel.systolic_cm_s * bump
        return vessel.diastolic_cm_s + (vessel.systolic_cm_s - vessel.diastolic_cm_s) * bump
    if vessel.shape == "pump":
        return -vessel.diastolic_cm_s * math.sin(math.pi * (share - _SYSTOLE) / (1 - _SYSTOLE))
    if vessel.shape == "triphasic" and share < FILLED:
        back = math.sin(math.pi * (share - _SYSTOLE) / (FILLED - _SYSTOLE))
        return vessel.diastolic_cm_s - (vessel.diastolic_cm_s + vessel.reversal_cm_s) * back
    return vessel.diastolic_cm_s


def top_speed(vessel: Vessel) -> float:
    """The speed in cm/s on the axis at the top of systole."""
    return vessel.systolic_cm_s if vessel.shape == "wave" else waveform(vessel, _SYSTOLE / 2)


def speed_table(maps: Any, speeds: Mapping[str, Vessel] | None) -> tuple[dict[str, Vessel], dict]:
    """The :class:`Vessel` of every name, and what a record says of it: :data:`VESSELS` times what the heart of
    ``maps`` ejects over the same heart in health (``heart_function.stroke_share``), but for the ``speeds`` that the
    caller gives and for the vessels of the brain (:data:`AUTOREGULATED`)."""
    from spectramr_io.heart_function import stroke_share

    given, share = dict(speeds or {}), stroke_share(maps)
    if share == 1.0:
        return VESSELS | given, {}
    slower = {
        name: replace(
            v, systolic_cm_s=share * v.systolic_cm_s, diastolic_cm_s=share * v.diastolic_cm_s,
            reversal_cm_s=share * v.reversal_cm_s,
        )
        for name, v in VESSELS.items() if name not in AUTOREGULATED
    }  # fmt: skip
    said = {
        "speeds_given": sorted(given),
        "speeds_autoregulated": sorted(AUTOREGULATED - set(given)),
    }
    return VESSELS | slower | given, {"stroke_share": share, **said}


def turning(table: Mapping[str, Vessel], names: Iterable[str]) -> dict:
    """``{"reversal_cm_s": ..., "wave": ...}`` of the ``triphasic`` ones and those of an own wave among ``names``, for a record."""
    back = {n: table[n].reversal_cm_s for n in names if table[n].shape == "triphasic"}
    own = {n: list(table[n].wave) for n in names if table[n].shape == "wave"}
    return ({"reversal_cm_s": back} if back else {}) | ({"wave": own} if own else {})


def _cell_mm(maps: Any) -> tuple[float, float]:
    return tuple(
        maps.fov_mm[a] / (maps.pd.shape[a] // maps.oversample) / maps.oversample for a in (0, 1)
    )


def _positions(maps: Any) -> tuple[Any, Any]:
    """``(y, x)`` in mm of every cell centre."""
    import torch

    axes = []
    for a, d in enumerate(_cell_mm(maps)):
        n, pixel = maps.pd.shape[a], d * maps.oversample
        low = -(n // maps.oversample // 2 + 0.5) * pixel
        axes.append(low + (torch.arange(n, device=maps.pd.device, dtype=torch.float64) + 0.5) * d)
    return tuple(torch.meshgrid(*axes, indexing="ij"))


def _regions(mask: Any) -> list[Any]:
    """The 8-connected regions of ``mask``."""
    import torch
    from torch.nn import functional as F

    ids = torch.arange(1, mask.numel() + 1, device=mask.device, dtype=torch.float32)
    ids = ids.reshape(1, 1, *mask.shape) * mask
    while True:
        spread = F.max_pool2d(ids, 3, 1, 1) * mask
        if torch.equal(spread, ids):
            break
        ids = spread
    ids = ids[0, 0]
    return [ids == i for i in torch.unique(ids) if i > 0]


def _wall_share(region: Any, maps: Any) -> Any:
    """Per cell of ``region`` its distance to the wall over the largest one, ``(n,)``."""
    import torch
    from torch.nn import functional as F

    grown = F.max_pool2d(region[None, None].float(), 3, 1, 1)[0, 0] > 0
    wall = grown & ~region
    size = torch.tensor(_cell_mm(maps), device=region.device, dtype=torch.float32)
    inside, outside = region.nonzero() * size, wall.nonzero() * size
    if not outside.numel():
        raise ValueError("vessel_velocity: a blood region has no wall")
    far = torch.cdist(inside, outside).amin(dim=1) - size.min() / 2
    return far / far.max()


def _name(maps: Any, region: Any, y: Any, x: Any) -> str:
    cy, cx = float(y[region].mean()), float(x[region].mean())
    near = lambda px, py: math.hypot(cx - px, cy - py)  # noqa: E731
    anatomy, record = maps.record.get("anatomy"), maps.record
    if anatomy == "heart":
        if near(24.0, 56.0) < 8.0:
            return "aorta"
        lv = record["lv_centre_mm"]
        return (
            "left_ventricle" if near(lv[0], lv[1]) < record["lv_radii_mm"][0] else "right_ventricle"
        )
    if anatomy == "abdomen":
        if near(9.0, 18.0) < 8.0:
            return "aorta"
        return "vena_cava" if near(-15.0, 20.0) < 8.0 else "liver_vein"
    if anatomy == "thorax":
        return "heart_and_great_vessels"
    if placed := record.get("vessels") or record.get("cerebral_vessels"):
        return min(placed, key=lambda n: near(placed[n][0], placed[n][1]))
    raise ValueError(
        f"vessel_velocity: no named vessels in anatomy {anatomy!r}; a brain needs "
        "add_cerebral_vessels first"
    )


def _blood_values(field_t: float) -> dict[str, float]:
    """The maps of the blood in the heart of a patient at ``field_t``."""
    from spectramr_io import patient_twin as pt

    heart = pt.render_patient(
        pt.PatientSpec("heart", "healthy", 0, tissue_cv=0.0),
        matrix=128, fov_mm=400.0, field_t=field_t,
    )  # fmt: skip
    cell = (heart.labels == heart.label_names.index("blood")).nonzero()[0]
    return {n: getattr(heart, n)[cell[0], cell[1]].item() for n in _BLOOD_MAPS}


def add_cerebral_vessels(maps: Any, *, footprint: str = "disc") -> Any:
    """``maps`` of a brain with four large vessels labelled blood, with the blood values of the
    heart at the same field. Their positions ``(x, y)`` and radii are ASSUMPTIONS.

    ``footprint="disc"`` draws every vessel as a disc. ``"path"`` draws a vessel that runs in the plane,
    the middle cerebral arteries, where its path of ``vessel_volume.add_cerebral_paths`` is in the
    middle of the slice: a band along x from where it bends into the slice to its end. ``record`` names
    the choice as ``cerebral_vessels_footprint``."""
    import torch

    if footprint not in ("disc", "path"):
        raise ValueError(f"add_cerebral_vessels: footprint {footprint!r} is not 'disc' or 'path'")
    if maps.record.get("anatomy") != "brain":
        raise ValueError("add_cerebral_vessels needs a brain")
    ax, ay, _ = maps.record["pial_semi_axes_mm"]
    placed = {
        "middle_cerebral_left": (0.68 * ax, -7.0, 2.5),
        "middle_cerebral_right": (-0.68 * ax, -7.0, 2.5),
        "anterior_cerebral": (0.0, -0.45 * ay, 2.0),
        "sagittal_sinus": (0.0, ay - 2.0, 4.5),
    }
    if footprint == "path":
        from spectramr_io.vessel_path import cerebral_paths
        from spectramr_io.vessel_volume import paint_vessels

        paths = cerebral_paths(maps.record["pial_semi_axes_mm"])
        lying = {n: paths[n] for n in placed if any(VESSELS[n].direction[:2])}
        placed = {n: v for n, v in placed.items() if n not in lying}
        (maps,) = paint_vessels([maps], lying)
    values, code = _blood_values(maps.field_t), maps.label_names.index("blood")
    y, x = _positions(maps)
    mask = torch.zeros_like(maps.labels, dtype=torch.bool)
    for px, py, radius in placed.values():
        mask |= (x - px) ** 2 + (y - py) ** 2 <= radius**2
    painted = {
        n: torch.where(mask, torch.full_like(getattr(maps, n), v), getattr(maps, n))
        for n, v in values.items()
    }
    labels = torch.where(mask, torch.full_like(maps.labels, code), maps.labels)
    lesion = torch.where(mask, torch.zeros_like(maps.lesion), maps.lesion)
    record = maps.record | {
        "cerebral_vessels": {n: [px, py, r] for n, (px, py, r) in placed.items()},
        "cerebral_vessels_status": "assumption",
        "cerebral_vessels_footprint": footprint,
    }
    return replace(maps, **painted, labels=labels, lesion=lesion, record=record)


_BLOOD_MAPS = ("t1_ms", "t2_ms", "pd", "adc", "ppm")


def vessel_velocity(
    maps: Any,
    *,
    frames: int = 16,
    profile: str = "laminar",
    speeds: Mapping[str, Vessel] | None = None,
    jet: Jet | None = None,
    heartbeat: Heartbeat | None = None,
    inflow: bool = True,
    turbulence: Turbulence | None = None,
) -> VelocityField:
    """The velocity of the blood of ``maps``, ``frames`` frames over a beat, on their device.
    ``profile`` is ``laminar`` (``1 - (r/R)^2`` of the axis speed) or ``plug``. ``speeds`` replaces
    entries of :data:`VESSELS`, which follow the stroke volume of a heart with a ``HeartFunction``. Use ``dataclasses.replace(maps, flow=...)``; ``.record`` states what was used.
    ``turbulence`` spreads the velocities behind the stenosis of a vessel along a path or of a net; a slice through
    a disc is at the throat, where there is none."""
    import torch

    if profile not in ("laminar", "plug"):
        raise ValueError(f"vessel_velocity: profile {profile!r} is not 'laminar' or 'plug'")
    if not isinstance(frames, int) or frames < 1:
        raise ValueError(f"vessel_velocity: frames must be a positive int, got {frames!r}")
    (table, ejected), own_paths = speed_table(maps, speeds), maps.record.get("vessel_paths", {})
    paths = {**own_paths, **maps.record.get("vessel_nets", {})}
    if unknown := sorted(set(speeds or {}) - set(VESSELS) - set(paths)):
        raise ValueError(f"vessel_velocity: unknown vessels {unknown}; known: {sorted(VESSELS)}")
    blood = maps.labels == maps.label_names.index("blood")
    y, x = _positions(maps)
    if paths:
        from spectramr_io.vessel_volume import _blood, _heights, slice_flow

        (blood,) = _blood([maps], own_paths, _heights([maps]))
    regions = _regions(blood)
    names = [_name(maps, r, y, x) for r in regions]
    if missing := sorted(set(paths) - set(table)):
        raise ValueError(f"vessel_velocity: no speeds for the painted {missing}")
    if not names and not paths:
        raise ValueError("vessel_velocity: the maps hold no blood")
    if jet is not None and jet.vessel not in (*names, *paths):
        raise ValueError(
            f"vessel_velocity: no {jet.vessel!r} here; found {sorted({*names, *paths})}"
        )
    out = torch.zeros((frames, 3, *maps.pd.shape), dtype=torch.float32, device=maps.pd.device)
    shares = [(i + 0.5) / frames for i in range(frames)]
    for region, name in zip(regions, names, strict=True):
        vessel = table[name]
        depth = _wall_share(region, maps)
        r = 1.0 - depth
        gain = torch.ones_like(depth) if profile == "plug" else 1.0 - r**2
        if jet is not None and jet.vessel == name:
            core = 1.0 - jet.narrowing
            own = top_speed(vessel)
            peak = jet.peak_cm_s or own / core**2
            inside = r <= core
            gain = torch.ones_like(depth) if profile == "plug" else 1.0 - (r / core) ** 2
            gain = torch.where(inside, gain * (peak / own), torch.zeros_like(gain))
        axis = torch.tensor(vessel.direction, dtype=torch.float32, device=out.device)
        axis = axis / axis.norm()
        beat = torch.tensor(
            [waveform(vessel, s) for s in shares], dtype=torch.float32, device=out.device
        )
        out[:, :, region] = beat[:, None, None] * axis[None, :, None] * gain.float()[None, None]
    along = None
    if paths:
        along = slice_flow(
            maps,
            table,
            frames=frames,
            profile=profile,
            jet=jet,
            heartbeat=heartbeat,
            turbulence=turbulence,
        )
        for i in range(frames):
            out[i] += along.on_grid(i)[:, 0]
    used = {
        n: [table[n].systolic_cm_s, table[n].diastolic_cm_s, *table[n].direction]
        for n in (*names, *paths)
    }
    record = {"status": "assumption", "profile": profile, "vessels": used}
    record |= turning(table, used) | ejected
    if jet is not None:
        record["jet"] = [jet.vessel, jet.narrowing, jet.peak_cm_s]
    if along is not None:
        record |= along.record
    elif turbulence is not None:
        raise ValueError(
            "vessel_velocity: turbulence needs a stenosis of a vessel along a path or of a net; a slice through "
            "a disc is at the throat"
        )
    if own_paths:
        record["paths"] = {n: p.record() for n, p in own_paths.items()}
    if nets := maps.record.get("vessel_nets", {}):
        record["nets"] = {n: net.record() for n, net in nets.items()}
    return VelocityField(out, heartbeat=heartbeat, inflow=inflow, record=record, along=along)
