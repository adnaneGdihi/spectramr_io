"""The CSF of a slab, the fourth ventricle, and what breathing adds. SIMULATED.

:func:`csf_slab` stacks the fields of ``csf_flow.csf_velocity`` into the ``VolumeFlow`` that ``scanner_volume.play_volume`` takes.
Every slice keeps the stroke volume of its own height. CSF stays in the slab, so its signal has no inflow effect.
Runs on the device of the maps.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any

from spectramr_io.tissue_maps import TissueMaps
from spectramr_io.tissue_ops import fill, tissue_mask, values_of

if TYPE_CHECKING:
    from spectramr_io.csf_flow import CsfPulse
    from spectramr_io.heart_rhythm import Heartbeat

__all__ = ["FOURTH_MM", "CsfBreath", "add_fourth_ventricle", "csf_slab"]

#: Centre height and semi-axes (left-right, front-back, up-down) of the fourth ventricle, mm: 1.8 mL that begins where the
#: aqueduct ends. ASSUMPTIONS, as is its place behind the aqueduct.
FOURTH_MM = (-45.0, (7.5, 4.5, 13.0))
_BEHIND_MM = 3.0


@dataclass(frozen=True)
class CsfBreath:
    """The speed that breathing adds to CSF, over the cardiac peak of the same place: means of the up and down speeds of
    Takizawa et al. 2017 (10.1186/s12987-017-0074-1) for breaths of 6 s, 0.109 and 0.121 over 0.216 and 0.219 cm/s in the aqueduct, and
    0.384 and 0.348 over 0.948 and 0.976 cm/s at the foramen magnum. ``phase`` is the share of the breath at which the images
    are taken, 0 the start of inspiration. A breath is long against a beat, so the speed is one number for all frames.
    That CSF rises in inspiration, and as a sine, is an ASSUMPTION."""

    phase: float = 0.25
    ventricles: float = (0.109 + 0.121) / (0.216 + 0.219)
    neck: float = (0.384 + 0.348) / (0.948 + 0.976)

    def __post_init__(self) -> None:
        if not 0 <= self.phase <= 1:
            raise ValueError(f"CsfBreath: phase must be in [0, 1], got {self.phase}")
        for name in ("ventricles", "neck"):
            if not (math.isfinite(v := getattr(self, name)) and v >= 0):
                raise ValueError(f"CsfBreath: {name} must be finite and not negative, got {v}")

    def over_peak(self, place: str) -> float:
        """The speed upwards over the cardiac peak in the CSF ``place`` of ``csf_velocity``."""
        size = self.neck if place == "subarachnoid" else self.ventricles
        return size * math.sin(2 * math.pi * self.phase)

    def record(self) -> dict:
        return asdict(self)


def add_fourth_ventricle(maps: TissueMaps) -> TissueMaps:
    """``maps`` of a slice of a brain with the fourth ventricle, which the patient lacks, in the brain stem and cerebellum. The volume
    of the aqueduct enters it at the top and leaves evenly on the way down through the outlets."""
    from spectramr_io.csf_flow import _BEHIND, _checked
    from spectramr_io.vessel_flow import _positions

    z = _checked(maps, "add_fourth_ventricle")
    middle, (a, b, c) = FOURTH_MM
    left = 1.0 - ((z - middle) / c) ** 2
    if left <= 0:
        raise ValueError(
            f"add_fourth_ventricle: it runs from {middle - c:g} to {middle + c:g} mm, and this slice is at {z:g} mm"
        )
    y, x = _positions(maps)
    behind = _BEHIND * float(maps.record["pial_semi_axes_mm"][1]) + _BEHIND_MM
    disc = ((x / a) ** 2 + ((y - behind) / b) ** 2 <= left) & tissue_mask(
        maps, "cerebellum_brainstem"
    )
    if not bool(disc.any()):
        raise ValueError("add_fourth_ventricle: no cell of the brain stem lies in it; raise matrix")
    values = {**values_of(maps, ("csf", "ventricle"), "csf"), "ppm": 0.0, "lesion": 0.0}
    note = {"centre_mm": [0.0, behind, middle], "semi_axes_mm": [a, b, c], "status": "assumption"}
    out = fill(maps, disc, values, "ventricle")
    return replace(out, record={**maps.record, "fourth_ventricle": note})


def through_fourth(z: float) -> float:
    """The share of the volume of the aqueduct that passes the height ``z`` of the fourth ventricle."""
    middle, (_, _, c) = FOURTH_MM
    return min(max((z - middle + c) / (2 * c), 0.0), 1.0)


def csf_slab(
    layers: Sequence[TissueMaps], *, pulse: CsfPulse | None = None, frames: int = 16, rr_ms: float = 870.0,
    heartbeat: Heartbeat | None = None, profile: str = "laminar", breath: CsfBreath | None = None,
) -> Any:  # fmt: skip
    """The ``volume_flow.VolumeFlow`` of the CSF of ``layers``, axial slices of one brain from the lowest to the highest;
    the options are those of ``csf_velocity``. A scan takes one flow, so blood does not move in the same slab."""
    import numpy as np
    import torch

    from spectramr_io.csf_flow import CsfPulse as Pulse
    from spectramr_io.csf_flow import csf_parts, csf_velocity
    from spectramr_io.volume_flow import VolumeFlow, stack_identity

    layers = list(layers)
    if not layers:
        raise ValueError("csf_slab: needs at least one slice")
    fields = [
        csf_velocity(
            m, pulse=pulse, frames=frames, rr_ms=rr_ms, heartbeat=heartbeat, profile=profile, breath=breath, inflow=False
        )
        for m in layers
    ]  # fmt: skip
    pulse = pulse or Pulse()
    shape = (len(layers), *layers[0].pd.shape)
    cells, unit, vessel, waves, notes = [], [], [], [], []
    for k, field in enumerate(fields):
        # Every part of a slice moves with one wave; its cells differ by a constant.
        parts = csf_parts(layers[k], pulse, profile)
        speed = field.velocity_cm_s[:, 2].flatten(1).double()
        for name, note in field.record["csf"].items():
            own = parts[name][0].flatten().nonzero()[:, 0]
            wave = speed[:, own].mean(1)
            gain = (speed[:, own] * wave[:, None]).sum(0) / wave.square().sum().clamp_min(1e-30)
            cells.append(own + k * shape[1] * shape[2])
            unit.append(torch.stack([gain * 0, gain * 0, gain]))
            vessel.append(torch.full_like(own, len(waves)))
            waves.append(wave)
            notes.append({"layer": k, "part": name, **note})
    index = torch.cat(cells)
    never = torch.full((2, len(index)), math.inf, dtype=torch.float64, device=index.device)
    return VolumeFlow(
        shape=shape, cells=index, unit=torch.cat(unit, 1).float(), vessel=torch.cat(vessel),
        waves_cm_s=np.asarray(torch.stack(waves).cpu()), travel_mm=never, onward_mm=never.clone(),
        heartbeat=heartbeat, inflow=False,
        record={**stack_identity(layers), "csf": notes, "status": "assumption"},
    )  # fmt: skip
