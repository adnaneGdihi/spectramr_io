"""How a low-field scanner shows an image of a stronger one: voxels, blur and noise of a measured
protocol. :class:`spectramr_io.subjects.mri.target_scanner.TargetScanner` is the transform."""

from spectramr_io.low_field.inplane import scanner_grid, show_on_scanner
from spectramr_io.low_field.noise import white_noise
from spectramr_io.low_field.protocols import LOW_FIELD_PROTOCOLS, low_field_protocol

__all__ = [
    "LOW_FIELD_PROTOCOLS",
    "low_field_protocol",
    "scanner_grid",
    "show_on_scanner",
    "white_noise",
]
