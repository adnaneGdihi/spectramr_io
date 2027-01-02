"""``RandomB0Distortion``: a geometric distortion by a smooth random field (Rust
``transforms::project::b0_distortion``)."""

from __future__ import annotations

from typing import Any

from spectramr_io.subjects.transform import NativeStage, Transform


class RandomB0Distortion(NativeStage, Transform):
    """Warp the images by a smooth drawn field of at most ``max_displacement`` voxels.

    The field and its strength come from the stage's stream in the active ``draw_scope``.
    """

    _plane_stage = "RandomB0Distortion"

    def __init__(
        self,
        max_displacement: float = 2.0,
        p: float = 0.5,
        field_strength: float = 3.0,
        **kwargs: Any,
    ):
        super().__init__(p=p, **kwargs)
        self.max_displacement = max_displacement
        # Kept for the caller's record: the warp does not read it.
        self.field_strength = field_strength
