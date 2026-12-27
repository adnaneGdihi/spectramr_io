"""Drift correction of temperature maps: the field drifts and the heated spot does not, so a
low-order surface fitted over unheated tissue is the drift (De Poorter et al. 1995,
doi:10.1002/mrm.1910330111; Ishihara et al. 1995, doi:10.1002/mrm.1910340606)."""

from __future__ import annotations

from typing import Any

__all__ = ["correct_drift"]


def correct_drift(temperature: Any, reference: Any, *, order: int = 1) -> Any:
    """``temperature (..., E, H, W)`` less the polynomial of total degree ``order`` (0 to 3) that the
    ``pc_background`` solver fits to each frame over ``reference (H, W)`` (nonzero: unheated tissue,
    at least 10 voxels per term). NaN voxels are left out of the fit and stay NaN. In float32, on
    the device of ``temperature``."""
    import torch

    from spectramr_io.solvers.api import solve

    if not isinstance(temperature, torch.Tensor) or not temperature.is_floating_point():
        raise ValueError("correct_drift: temperature must be a real floating tensor")
    h, w = temperature.shape[-2:]
    if tuple(reference.shape) != (h, w) or reference.device != temperature.device:
        raise ValueError(f"correct_drift: reference must be ({h}, {w}) on {temperature.device}")
    frames = temperature.reshape(-1, h, w)
    known = torch.isfinite(frames)
    filled = torch.where(known, frames, 0.0).to(torch.complex64)
    use = ((reference != 0) & known).to(torch.float32).contiguous()
    fit = solve("pc_background", filled, mask=use, order=order).outputs["corrected"].real
    out = torch.where(known, fit.to(temperature.dtype), torch.nan)
    return out.reshape(temperature.shape)
