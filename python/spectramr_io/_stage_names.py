"""The MRI stages ``spectramr_io.<name>`` serves, by module under :mod:`spectramr_io.subjects.mri`.

Apart from that package so that ``import spectramr_io`` reads the names without importing torch.
"""

from __future__ import annotations

STAGES: dict[str, tuple[str, ...]] = {
    "acquired_extent": ("RefuseSpatialAugmentationOfPaddedSlice", "StampAcquiredExtent"),
    "coordinate_grid": ("CoordinateGridTransform",),
    "intensity_augmentation": (
        "RandomBrightness",
        "RandomContrast",
        "RandomMotionBlur",
        "RandomRicianNoise",
    ),
    "kspace_truncation": ("KSpaceTruncation",),
    "realistic_degradations": ("RandomB0Distortion",),
    "temporal_aug": ("FrameDropoutTransform", "PhaseShiftTransform", "TemporalFlipTransform"),
}
