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
    "geometric": ("EnsureSpatialConsistency", "SmartGeometricStandardization"),
    "graph_encoding": ("GraphEncodingTransform",),
    "joint_rotation": ("JointKSpaceImageRotation",),
    "minimum_spatial_size": ("_EnsureMinimumSpatialSize",),
    "multi_echo": ("BundleMultiEcho",),
    "resample_to_reference": ("_ResampleToReferenceTransform",),
    "resolution_degradation": ("ResolutionDegradation",),
    "slab_transforms": ("SelectMiddleSlice", "SlabToChannel"),
    "slice_profile": ("SliceProfileTransform",),
    "coil_subset": ("CoilDropout", "CoilSubset"),
    "coil_whitening": ("CoilWhitening",),
    "espirit_sensitivity": ("ESPIRiTSensitivityTransform",),
    "foreground_mask_extractor": ("ForegroundMaskExtractor",),
    "hardware_unwarp": ("HardwareUnwarp",),
    "homomorphic_bias_field": (
        "HomomorphicBiasFieldCorrection",
        "HomomorphicBiasFieldDecomposition",
    ),
    "kspace_coil_transforms": ("CoilCombineTransform", "ComplexToRealTransform"),
    "svd_coil_compression": ("SVDCoilCompressionOnInput",),
    "acquisition_metadata": ("LoadAcquisitionMetadata",),
    "chain_bookkeeping": ("_KSpaceToInputTransform",),
    "digital_twin_degradation": ("DigitalTwinDegradation",),
    "dwi_metadata": ("LoadDWIMetadata",),
    "normalization": ("ImageNormalizationTransform", "KSpaceNormalizationTransform"),
    "operator_consistent_augmentation": ("OperatorConsistentAugmentation",),
    "qmap_ulf_operator": ("SimulateULFFromQMaps",),
    "synthetic_lesion": ("SyntheticLesionTransform",),
    "synthetic_marker": ("SyntheticMarkerTransform",),
    "target_scanner": ("TargetScanner",),
    "transforms": ("NormalizeTransform",),
    "ulf_noise_gate": ("NoiseGateTransform",),
}
