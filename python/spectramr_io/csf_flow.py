r"""Cerebrospinal fluid that moves to and fro with the heartbeat. SIMULATED.

Blood that enters the head in systole pushes CSF down through the aqueduct and the foramen magnum, and it returns in diastole:
over a beat almost nothing is gained. :func:`csf_velocity` gives the CSF of an axial slice of a brain that velocity, as the
``VelocityField`` that ``play`` and ``acquire_phase_contrast`` take. The volume that passes a level in half a beat is the
stroke volume there, so through-plane speed is

.. math:: v_z(t) = -\frac{\pi V(z)}{T A(z)} \cos 2\pi (t/T - \phi(z)) + \bar{v},

with :math:`A` the area of the CSF of the slice. Stroke volumes, phases and areas of the aqueduct are measured; how they fall
off with height is an ASSUMPTION (``docs/patient-twin.md``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

from spectramr_io.csf_slab import CsfBreath, through_fourth
from spectramr_io.patient_motion import Heartbeat
from spectramr_io.tissue_maps import Slab, TissueMaps
from spectramr_io.tissue_ops import fill, tissue_mask, values_of
from spectramr_io.velocity_field import VelocityField
from spectramr_io.vessel_flow import _cell_mm, _positions

__all__ = ["CsfPulse", "add_aqueduct", "csf_velocity", "csf_waves"]

#: Heights in mm from the reference slice between which the aqueduct runs, and where the foramen magnum lies. Assumptions.
AQUEDUCT_MM, FORAMEN_MM = (-32.0, -12.0), -75.0
#: Top of the ventricles, mm. Assumption, from the drawn ones.
VENTRICLE_TOP_MM = 21.0
#: Place of the aqueduct behind the centre, over the half length of the brain. Assumption.
_BEHIND = 0.33
#: Share of the beat at which arterial flow peaks: the middle of the systole of ``vessel_flow``.
_PEAK = 0.175


@dataclass(frozen=True)
class CsfPulse:
    """How much CSF moves. ``aqueduct_ul`` and ``subarachnoid_ul`` are the stroke volumes in mm^3 through the aqueduct and
    through the subarachnoid space at the top of the neck, of 36 healthy adults (10.1186/s12987-024-00520-0). The caudal flow
    peaks later than arterial flow by ``aqueduct_lag_deg`` in the ventricles, and by ``lags_deg`` (at the neck, before the pons)
    outside them (10.3171/jns.2006.104.5.810, abstract read; that lag means later is our reading). ``net_ml_min`` goes through the
    aqueduct, positive upwards: measured -0.47 +- 0.47, 0 here."""

    aqueduct_ul: float = 43.0
    subarachnoid_ul: float = 615.0
    aqueduct_lag_deg: float = 52.5
    lags_deg: tuple[float, float] = (5.1, 22.1)
    net_ml_min: float = 0.0

    def __post_init__(self) -> None:
        for name in ("aqueduct_ul", "subarachnoid_ul"):
            if not (math.isfinite(v := getattr(self, name)) and v >= 0):
                raise ValueError(f"CsfPulse: {name} must not be negative, got {v}")
        numbers = (self.aqueduct_lag_deg, *self.lags_deg, self.net_ml_min)
        if len(self.lags_deg) != 2 or not all(math.isfinite(v) for v in numbers):
            raise ValueError(
                "CsfPulse: the lags (two outside the ventricles) and net_ml_min must be finite"
            )


def _checked(maps: Any, op: str) -> float:
    """The height of the slice ``maps``, or a refusal."""
    if isinstance(maps, Slab) or not isinstance(maps, TissueMaps):
        raise ValueError(f"{op}: needs the TissueMaps of one slice; map it over the slices")
    if maps.record.get("anatomy") != "brain":
        raise ValueError(f"{op} needs a brain")
    z = maps.record.get("volume", {}).get("z_mm", maps.record.get("slice_z_mm"))
    if z is None:
        raise ValueError(f"{op}: the record of these maps does not say at what height the slice is")
    return float(z)


def add_aqueduct(maps: TissueMaps, *, diameter_mm: float = 1.9) -> TissueMaps:
    """``maps`` of a brain with the cerebral aqueduct, which the patient lacks, as a disc of ventricle in the brain stem. The
    diameter is that of 10.1002/jmri.70139 (1.9 +- 0.3 mm). The slice must cut it: :data:`AQUEDUCT_MM`."""
    z = _checked(maps, "add_aqueduct")
    low, high = AQUEDUCT_MM
    if not low <= z <= high:
        raise ValueError(
            f"add_aqueduct: it runs from {low:g} to {high:g} mm, and this slice is at {z:g} mm; "
            "take one of render_volume"
        )
    if not (math.isfinite(diameter_mm) and diameter_mm > 0):
        raise ValueError(f"add_aqueduct: diameter_mm must be positive, got {diameter_mm}")
    if max(cell := _cell_mm(maps)) > diameter_mm / 2:
        raise ValueError(
            f"add_aqueduct: cells of {max(cell):.2g} mm cannot hold {diameter_mm:g} mm; raise matrix or oversample"
        )
    y, x = _positions(maps)
    centre = _BEHIND * float(maps.record["pial_semi_axes_mm"][1])
    disc = x**2 + (y - centre) ** 2 <= (diameter_mm / 2) ** 2
    values = {**values_of(maps, ("csf", "ventricle"), "csf"), "ppm": 0.0, "lesion": 0.0}
    out = fill(maps, disc, values, "ventricle")
    note = {"centre_mm": [0.0, centre], "diameter_mm": float(diameter_mm), "status": "assumption"}
    return replace(out, record={**maps.record, "aqueduct": note})


def _aqueduct(maps: TissueMaps) -> tuple[Any, Any]:
    """The cells of the painted aqueduct and their distance to its axis over its radius; none if there is none."""
    import torch

    note = maps.record.get("aqueduct")
    if note is None:
        return torch.zeros_like(maps.labels, dtype=torch.bool), maps.pd
    (cx, cy), radius = note["centre_mm"], note["diameter_mm"] / 2
    y, x = _positions(maps)
    r = ((x - cx) ** 2 + (y - cy) ** 2).sqrt() / radius
    return r <= 1.0, r.float()


def _between(z: float, low: float, high: float) -> float:
    """1 below ``low``, 0 above ``high``, linear between."""
    return min(max((high - z) / (high - low), 0.0), 1.0)


def _parts(maps: TissueMaps, pulse: CsfPulse, profile: str) -> dict[str, tuple]:
    """Of each part of the CSF of a slice: its cells, stroke volume in mm^3, lag in degrees, net flow in mm^3/s and the share of
    the mean speed per cell (None: all alike)."""
    import torch

    z = _checked(maps, "csf_velocity")
    tube, r = _aqueduct(maps)
    top = float(maps.record["pial_semi_axes_mm"][2])
    neck, pons = pulse.lags_deg
    outside = neck + (pons - neck) * _between(-z, 30.0, -FORAMEN_MM)
    shape = torch.ones_like(r) if profile == "plug" else (1.0 - r**2).clamp_min(0.0)
    inside = pulse.aqueduct_ul * _between(z, AQUEDUCT_MM[1], VENTRICLE_TOP_MM)
    net, fourth = pulse.net_ml_min * 1e3 / 60.0, 0.0
    if "fourth_ventricle" in maps.record:
        inside, fourth = pulse.aqueduct_ul * through_fourth(z), net * through_fourth(z)
    around = pulse.subarachnoid_ul * _between(z, FORAMEN_MM, top)
    ventricle = tissue_mask(maps, "ventricle") & ~tube
    return {
        "aqueduct": (tube, pulse.aqueduct_ul, pulse.aqueduct_lag_deg, net, shape),
        "ventricle": (ventricle, inside, pulse.aqueduct_lag_deg, fourth, None),
        "subarachnoid": (tissue_mask(maps, "csf") & ~tube, around, outside, 0.0, None),
    }


def csf_waves(
    maps: TissueMaps, pulse: CsfPulse, *, frames: int, rr_ms: float, heartbeat: Heartbeat | None, profile: str,
    breath: CsfBreath | None,
) -> tuple[float, list[tuple]]:  # fmt: skip
    """The length of a beat in s and, of each part of the CSF of a slice, its name, its bool cells, its speed upwards in cm/s in
    every frame, the factor of each cell and what the record says."""
    import torch

    if profile not in ("laminar", "plug"):
        raise ValueError(f"csf_velocity: profile {profile!r} is not 'laminar' or 'plug'")
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 2:
        raise ValueError(f"csf_velocity: frames must be an int of at least 2, got {frames!r}")
    beat_s = (rr_ms if heartbeat is None else heartbeat.rr_ms) * 1e-3
    if not (math.isfinite(beat_s) and beat_s > 0):
        raise ValueError(f"csf_velocity: rr_ms must be positive, got {rr_ms}")
    share = (torch.arange(frames, dtype=torch.float64) + 0.5) / frames
    dy, dx = _cell_mm(maps)
    out = []
    for name, (cells, stroke, lag, steady, of) in _parts(maps, pulse, profile).items():
        count = int(cells.sum())
        if not count:
            continue
        area = count * dy * dx
        size = math.pi * stroke / beat_s / area
        turn = 2 * math.pi * (share - _PEAK - lag / 360.0)
        # mm/s to cm/s; caudal, along -z, first.
        rising = 0.0 if breath is None else breath.over_peak(name) * size
        beat = (0.1 * (steady / area + rising - size * torch.cos(turn))).to(
            device=maps.pd.device, dtype=torch.float32
        )
        gain = beat.new_ones(count) if of is None else of[cells].to(beat) / of[cells].mean()
        note = {
            "area_mm2": area,
            "stroke_ul": stroke,
            "lag_deg": lag,
            "peak_cm_s": 0.1 * size,
        } | ({} if breath is None else {"breath_cm_s": 0.1 * rising})
        out.append((name, cells, beat, gain, note))
    if not out:
        raise ValueError("csf_velocity: the slice holds no CSF")
    return beat_s, out


def csf_velocity(
    maps: TissueMaps, *, pulse: CsfPulse | None = None, frames: int = 16, rr_ms: float = 870.0,
    heartbeat: Heartbeat | None = None, profile: str = "laminar", blood: VelocityField | None = None,
    inflow: bool = True, breath: CsfBreath | None = None,
) -> VelocityField:  # fmt: skip
    """The moving CSF of an axial slice of a brain, ``frames`` over a beat: use ``dataclasses.replace(maps, flow=...)``.

    The CSF around the brain moves as a block, that of the ventricles too, and an aqueduct of :func:`add_aqueduct` with
    ``profile`` ``laminar`` or ``plug``. ``heartbeat`` sets the length of the beat, else ``rr_ms`` (870 ms is that of the
    measured stroke volumes). ``blood`` is the field of ``vessel_flow.vessel_velocity`` for the same maps, which the CSF joins; its
    frames, heartbeat and inflow then hold. Motion within the plane is left out. ``breath`` adds the speed at one phase of the breath (``csf_slab``)."""
    import torch

    z = _checked(maps, "csf_velocity")
    pulse = CsfPulse() if pulse is None else pulse
    if blood is not None:
        if heartbeat is not None and heartbeat != blood.heartbeat:
            raise ValueError("csf_velocity: blood brings its own heartbeat; leave it out")
        if blood.velocity_cm_s.shape[-2:] != maps.pd.shape:
            raise ValueError("csf_velocity: blood is not the field of these maps")
        frames, heartbeat = blood.frames, blood.heartbeat
    beat_s, waves = csf_waves(
        maps, pulse, frames=frames, rr_ms=rr_ms, heartbeat=heartbeat, profile=profile, breath=breath
    )
    speed = torch.zeros((frames, *maps.pd.shape), dtype=torch.float32, device=maps.pd.device)
    for _, cells, beat, gain, _ in waves:
        speed[:, cells] = beat[:, None] * gain
    velocity = torch.stack([torch.zeros_like(speed), torch.zeros_like(speed), speed], dim=1)
    note = {
        "csf": {name: about for name, *_, about in waves},
        "csf_z_mm": z,
        "rr_ms": beat_s * 1e3,
        "csf_profile": profile,
        "status": "assumption",
    } | ({} if breath is None else {"breath": breath.record()})
    if blood is not None:
        return replace(
            blood, velocity_cm_s=blood.velocity_cm_s + velocity, record={**blood.record, **note}
        )
    return VelocityField(velocity, heartbeat=heartbeat, inflow=inflow, record=note)
