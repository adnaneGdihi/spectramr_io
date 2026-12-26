"""Flow through a vessel from through-plane velocities, as ``phase_contrast`` gives them (cm/s),
and a mask of the lumen."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["VesselFlow", "vessel_flow_measures"]


@dataclass(frozen=True)
class VesselFlow:
    """Per frame: ``flow_ml_s``, the ``mean_cm_s`` and largest absolute ``peak_cm_s`` velocity over
    the lumen and its ``area_mm2``. Over one cycle: the volume that went forward (positive),
    backward, their difference, and ``net_ml`` per minute. Positive follows the velocity map."""

    flow_ml_s: np.ndarray
    mean_cm_s: np.ndarray
    peak_cm_s: np.ndarray
    area_mm2: np.ndarray
    forward_ml: float
    backward_ml: float
    net_ml: float
    output_l_min: float
    regurgitant_fraction: float


def vessel_flow_measures(
    velocity_cm_s: Any, mask: Any, *, pixel_area_mm2: float, period_ms: float
) -> VesselFlow:
    """``velocity_cm_s (T, H, W)``, frames evenly spaced over a beat of ``period_ms``; ``mask`` is
    ``(H, W)`` or ``(T, H, W)`` boolean. ``pixel_area_mm2`` is the area of a pixel in the slice."""
    import torch

    v = velocity_cm_s
    if not v.is_floating_point() or v.ndim != 3:
        raise ValueError("velocity_cm_s must be a real floating-point (T, H, W) tensor")
    if mask.dtype != torch.bool or mask.shape not in (v.shape, v.shape[1:]):
        raise ValueError(f"mask must be boolean, {tuple(v.shape[1:])} or {tuple(v.shape)}")
    if not (pixel_area_mm2 > 0 and period_ms > 0):
        raise ValueError("pixel_area_mm2 and period_ms must be positive")
    inside = mask.expand(v.shape)
    count = inside.sum((1, 2))
    if not bool(count.all()):
        raise ValueError("the mask is empty in some frame")
    kept = torch.where(inside, v.double(), 0.0)
    if not bool(kept.isfinite().all()):
        raise ValueError("the velocity is not finite inside the mask")
    total = kept.sum((1, 2))
    flow = (total * pixel_area_mm2 / 100).cpu().numpy()  # cm/s mm2 = 1/100 mL/s
    seconds = period_ms / 1000
    forward = float(np.clip(flow, 0, None).mean() * seconds)
    backward = float(np.clip(-flow, 0, None).mean() * seconds)
    return VesselFlow(
        flow_ml_s=flow,
        mean_cm_s=(total / count).cpu().numpy(),
        peak_cm_s=kept.abs().amax((1, 2)).cpu().numpy(),
        area_mm2=(count.double() * pixel_area_mm2).cpu().numpy(),
        forward_ml=forward,
        backward_ml=backward,
        net_ml=forward - backward,
        output_l_min=(forward - backward) * 60 / seconds / 1000,
        regurgitant_fraction=backward / forward if forward > 0 else float("nan"),
    )
