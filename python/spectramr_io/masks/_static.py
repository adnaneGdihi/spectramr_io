"""``masks.static_mask``: ``MaskGenerator.generate_mask`` for ``radial`` and ``spiral``, the one mask
a (height, width) plane and an acceleration make, on the trajectory's device."""

from __future__ import annotations

import math

import numpy as np
import torch

from spectramr_io.masks._traj import trajectory

__all__ = ["static_mask"]

_KINDS = ("radial", "spiral")
_SPIRAL_ARMS = 48  # the owner's baseline arm count at acceleration 1


def static_mask(
    mask_type: str,
    shape: tuple[int, ...],
    acceleration: float,
    *,
    golden_angle: bool = False,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bool,
) -> torch.Tensor:
    """``[H, W]`` mask of ``generate_mask(mask_type, shape, acceleration)``: ``int(H / R)`` radial
    spokes (``golden_angle`` steps their angle) or ``max(1, int(48 / R))`` spiral arms, each sample
    on its nearest bin. The trajectory is built where ``device`` says and rastered there with the
    owner's float32 expressions, so a CPU and a CUDA mask are the same bytes. Any other type, a
    ``golden_angle`` on a spiral, an acceleration that leaves no spoke, or a shape below 2-D raises."""
    if mask_type not in _KINDS:
        raise ValueError(f"Unknown static mask type: {mask_type} (radial or spiral)")
    if golden_angle and mask_type != "radial":
        raise ValueError("golden_angle steps the radial spokes only")
    if len(shape) < 2 or not all(int(n) > 0 for n in shape[-2:]):
        raise ValueError(f"a static mask needs a (H, W) plane, got {tuple(shape)}")
    if not math.isfinite(acceleration) or acceleration <= 0:
        raise ValueError(f"acceleration must be positive and finite, got {acceleration}")
    h, w = int(shape[-2]), int(shape[-1])
    if mask_type == "radial":
        params = {"num_spokes": int(h / acceleration), "golden_angle": bool(golden_angle)}
    else:
        params = {"num_arms": max(1, int(_SPIRAL_ARMS / acceleration))}
    traj, _ = trajectory(mask_type, (h, h), params, device=device)
    two_pi = 2 * np.pi
    x = torch.round((traj[0] / two_pi + 0.5) * w).long().clamp(0, w - 1)
    y = torch.round((traj[1] / two_pi + 0.5) * h).long().clamp(0, h - 1)
    mask = torch.zeros((h, w), dtype=torch.bool, device=traj.device)
    mask[y, x] = True
    return mask.to(dtype)
