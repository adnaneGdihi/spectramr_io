"""The MRI stages ``spectramr_io.<name>`` serves, by module under :mod:`spectramr_io.subjects.mri`.

Apart from that package so that ``import spectramr_io`` reads the names without importing torch.
"""

from __future__ import annotations

STAGES: dict[str, tuple[str, ...]] = {
    "geometric": ("EnsureSpatialConsistency", "SmartGeometricStandardization"),
    "graph_encoding": ("GraphEncodingTransform",),
    "joint_rotation": ("JointKSpaceImageRotation",),
    "minimum_spatial_size": ("_EnsureMinimumSpatialSize",),
    "multi_echo": ("BundleMultiEcho",),
    "resample_to_reference": ("_ResampleToReferenceTransform",),
    "resolution_degradation": ("ResolutionDegradation",),
    "slab_transforms": ("SelectMiddleSlice", "SlabToChannel"),
    "slice_profile": ("SliceProfileTransform",),
}
