"""The rotation of a spiral interleaf at each timepoint of an MR fingerprinting scan."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Final

import torch

ROTATION_SCHEDULES: Final[tuple[str, ...]] = ("golden_angle", "linear", "random")

#: Angle between successive interleaves, in radians: ``pi (3 - sqrt 5)``, 137.5 degrees.
SPIRAL_GOLDEN_ANGLE: Final[float] = math.pi * (3.0 - math.sqrt(5.0))


def _random_angles(t: torch.Tensor, _n_interleaves: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(int(seed))
    return torch.rand(t.numel(), generator=gen, dtype=torch.float64) * (2.0 * math.pi)


#: Angle of timepoint ``t`` per schedule: (t, n_interleaves, seed) -> radians.
_ROTATIONS: Final[dict[str, Callable[[torch.Tensor, int, int], torch.Tensor]]] = {
    "golden_angle": lambda t, _n, _seed: t * SPIRAL_GOLDEN_ANGLE,
    "linear": lambda t, n, _seed: t * (2.0 * math.pi / n),
    "random": _random_angles,
}


def rotation_angles(
    schedule: str, n_timepoints: int, n_interleaves: int, seed: int
) -> torch.Tensor:
    """The rotation angle of every timepoint's interleaf, in radians, shape ``(n_timepoints,)``."""
    if schedule not in _ROTATIONS:
        raise ValueError(
            f"Unknown spiral rotation schedule {schedule!r}; expected one of {ROTATION_SCHEDULES}."
        )
    angles = _ROTATIONS[schedule](
        torch.arange(n_timepoints, dtype=torch.float64), n_interleaves, seed
    )
    return torch.remainder(angles, 2.0 * math.pi).to(torch.float32)
