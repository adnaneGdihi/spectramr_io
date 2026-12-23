"""What a call of data off the grid ``(..., C, M)`` derives that the data does not carry."""

from __future__ import annotations

from typing import Any


def image_shape(
    name: str, maps: Any, x_init: Any, x_ref: Any, given: tuple[int, int] | None
) -> tuple[int, int]:
    """``(H, W)`` of a call whose data does not carry it."""
    seen = {tuple(t.shape[-2:]) for t in (maps, x_init, x_ref) if t is not None}
    if given is not None:
        seen.add(tuple(given))
    if len(seen) != 1:
        raise ValueError(
            f"{name}: give one image shape (H, W), by the maps, x_init, x_ref or image_shape=; "
            f"got {sorted(seen)}"
        )
    return seen.pop()


def measured(call: Any) -> list[tuple[str, float, str, float, bool]]:
    """Two requirements of samples off the grid, the worst item of each, in one device read:
    coils x samples with weight per pixel, and the largest |k_i|, at most 0.5 when a trajectory
    was given in cycles per voxel."""
    import torch

    k = call.trajectory
    coils, (h, w) = call.shapes["dims"][3], call.image[-2:]
    if call.weights is None:
        count = k.new_full((1,), k.shape[-1])
    else:
        count = (call.weights > 0).sum(-1).flatten().to(k.dtype)
    found = torch.stack([count.min(), k.abs().amax((-2, -1)).min()]).tolist()
    return [
        ("samples_per_pixel", coils * found[0] / (h * w), ">=", 1.0, coils * found[0] >= h * w),
        ("extent_radians", found[1], ">", 0.5, found[1] > 0.5),
    ]
