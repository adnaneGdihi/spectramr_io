"""The MRI stages ``spectramr_io.<name>`` serves, by module under :mod:`spectramr_io.subjects.mri`.

Apart from that package so that ``import spectramr_io`` reads the names without importing torch.
"""

from __future__ import annotations

STAGES: dict[str, tuple[str, ...]] = {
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
}
