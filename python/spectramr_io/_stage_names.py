"""The MRI stages ``spectramr_io.<name>`` serves, by module under :mod:`spectramr_io.subjects.mri`.

Apart from that package so that ``import spectramr_io`` reads the names without importing torch.
"""

from __future__ import annotations

STAGES: dict[str, tuple[str, ...]] = {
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
