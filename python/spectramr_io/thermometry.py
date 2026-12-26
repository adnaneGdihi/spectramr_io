"""Drift correction of temperature maps: the field drifts and the heated spot does not, so a
low-order surface fitted over unheated tissue is the drift (De Poorter et al. 1995,
doi:10.1002/mrm.1910330111; Ishihara et al. 1995, doi:10.1002/mrm.1910340606)."""

from __future__ import annotations

from typing import Any

__all__ = ["correct_drift"]


def correct_drift(temperature: Any, reference: Any, *, order: int = 1) -> Any:
    """``temperature (..., E, H, W)`` less the polynomial of total degree ``order`` (0, 1 or 2)
    fitted to it, per frame, over ``reference (H, W)`` (nonzero: unheated tissue). NaN voxels are
    left out of the fit and stay NaN. On the device of ``temperature``."""
    import torch

    if order not in (0, 1, 2):
        raise ValueError(f"correct_drift: order must be 0, 1 or 2, got {order!r}")
    if not isinstance(temperature, torch.Tensor) or not temperature.is_floating_point():
        raise ValueError("correct_drift: temperature must be a real floating tensor")
    h, w = temperature.shape[-2:]
    if tuple(reference.shape) != (h, w) or reference.device != temperature.device:
        raise ValueError(f"correct_drift: reference must be ({h}, {w}) on {temperature.device}")
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, h, dtype=torch.float64, device=temperature.device),
        torch.linspace(-1, 1, w, dtype=torch.float64, device=temperature.device),
        indexing="ij",
    )
    terms = [torch.ones_like(x), x, y, x * x, x * y, y * y][: (1, 3, 6)[order]]
    basis = torch.stack(terms, -1).reshape(h * w, -1)
    frames = temperature.reshape(-1, h * w).double()
    use = (reference.reshape(-1) != 0) & torch.isfinite(frames)
    if int(use.sum(-1).min()) < basis.shape[1]:
        raise ValueError("correct_drift: a frame has fewer reference voxels than terms")
    weighted = basis[None] * use[..., None]
    normal = weighted.transpose(1, 2) @ basis
    rhs = weighted.transpose(1, 2) @ torch.where(use, frames, 0.0)[..., None]
    fit = (basis @ torch.linalg.solve(normal, rhs))[..., 0]
    return (frames - fit).to(temperature.dtype).reshape(temperature.shape)
