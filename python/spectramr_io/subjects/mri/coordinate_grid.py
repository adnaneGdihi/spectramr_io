"""``CoordinateGridTransform``: the voxel coordinates of the input (Rust
``transforms::project::layout``)."""

from __future__ import annotations

from spectramr_io.subjects.transform import NativeStage, Transform


class CoordinateGridTransform(NativeStage, Transform):
    """Add ``coords``, the coordinates of ``input``'s voxels, and ``coord_resolution``, its shape.

    The coordinates are in ``[-1, 1]`` per axis, or voxel indices with ``normalize=False``.
    ``include_batch_dim`` gives them a leading axis of one; ``enabled=False`` adds nothing.
    """

    _plane_stage = "CoordinateGridTransform"

    def __init__(
        self, enabled: bool = True, normalize: bool = True, include_batch_dim: bool = True
    ):
        super().__init__()
        self.enabled = enabled
        self.normalize = normalize
        self.include_batch_dim = include_batch_dim
