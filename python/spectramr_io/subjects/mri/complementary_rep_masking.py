"""``ComplementaryRepMasking``: two sampling masks of one k-space, for training without ground truth."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from spectramr_io import _native as native
from spectramr_io.subjects.transform import NativeStage, Transform

#: ``cartesian_1d`` draws random lines. ``partial_fourier`` is given as the block
#: ``{name, fraction, side}``, the others by name.
PATTERNS: Final[tuple[str, ...]] = (
    "cartesian_1d",
    "equispaced",
    "partial_fourier",
    "golden_angle",
    "poisson_disk",
    "radial",
    "spiral",
)


class ComplementaryRepMasking(NativeStage, Transform):
    """``input`` is masked by ``M1``; ``loss_mask`` is ``M2``, over the acquired columns only.

    ``mode`` relates the two: ``independent`` draws again, ``complementary`` takes what ``M1``
    leaves out, ``same`` repeats ``M1`` and ``full_target`` takes every acquired column.
    ``pattern`` is one of :data:`PATTERNS`. The draws depend on ``seed``, the subject's ``file_id``
    and the slice, never on the epoch.
    """

    _plane_stage = "ComplementaryRepMasking"

    def __init__(
        self,
        acceleration: float = 2.0,
        center_fraction: float = 0.08,
        mode: str = "independent",
        seed: int = 0,
        pattern: str | Mapping[str, object] = "cartesian_1d",
    ) -> None:
        super().__init__()
        if isinstance(pattern, str) and pattern not in PATTERNS:
            raise ValueError(f"pattern={pattern!r} is not one of {list(PATTERNS)}")
        self.pattern = dict(pattern) if isinstance(pattern, Mapping) else pattern
        native.plane_project_check(
            self._plane_stage,
            {
                "acceleration": acceleration,
                "center_fraction": center_fraction,
                "mode": mode,
                "pattern": self.pattern,
            },
        )
        self.acceleration = float(acceleration)
        self.center_fraction = float(center_fraction)
        self.mode = mode
        self.seed = int(seed)
