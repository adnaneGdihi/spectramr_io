"""``StampAcquiredExtent`` and ``RefuseSpatialAugmentationOfPaddedSlice``: which part of a
zero-padded slice was acquired (Rust ``transforms::project::bookkeeping``)."""

from __future__ import annotations

from spectramr_io.subjects.transform import NativeStage, Transform


class StampAcquiredExtent(NativeStage, Transform):
    """Record the subject's grid as the acquisition: offset 0, native size = its shape."""

    _plane_stage = "StampAcquiredExtent"


class RefuseSpatialAugmentationOfPaddedSlice(NativeStage, Transform):
    """Raise when a spatial augmentation ran on a zero-padded slice.

    It reads the stamp of ``StampAcquiredExtent`` and refuses a subject without one.
    """

    _plane_stage = "RefuseSpatialAugmentationOfPaddedSlice"
