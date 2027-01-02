"""``SVDCoilCompressionOnInput``: the coils of every coil image reduced to a few virtual coils.

A virtual coil is defined up to one phase (``svd``) or sign (``eigh``) per slice. What a sample
got (the image the basis was fitted on, its physical coils, identity) is stamped on it under
``coil_compression``, on the CPU and on the device alike.
"""

from __future__ import annotations

from spectramr_io import _native as native
from spectramr_io.subjects.mri.keys import NON_COIL_KEYS
from spectramr_io.subjects.transform import NativeStage, Transform

#: What the compression did to the sample.
COIL_COMPRESSION_KEY = "coil_compression"


class SVDCoilCompressionOnInput(NativeStage, Transform):
    """Compresses to ``num_virtual_coils``, fitted on ``calibration_lines`` or the whole plane."""

    _plane_stage = "SVDCoilCompressionOnInput"
    _non_coil_keys = NON_COIL_KEYS

    def __init__(
        self,
        num_virtual_coils: int = 1,
        calibration_lines: int | None = None,
        basis_solver: str = "svd",
    ) -> None:
        super().__init__()
        native.plane_project_check(
            "SVDCoilCompressionOnInput",
            {
                "num_virtual_coils": num_virtual_coils,
                "calibration_lines": calibration_lines,
                "basis_solver": basis_solver,
            },
        )
        self.basis_solver = basis_solver
        self.num_virtual_coils = int(num_virtual_coils)
        self.calibration_lines = None if calibration_lines is None else int(calibration_lines)

    def _plane_options(self) -> dict[str, object]:
        return {
            "num_virtual_coils": self.num_virtual_coils,
            "calibration_lines": self.calibration_lines,
            "basis_solver": self.basis_solver,
            "non_coil": tuple(self._non_coil_keys),
            "observed": True,
        }

    def applied_record(self) -> dict[str, str]:
        """The declaration; what each sample got is its own stamp."""
        return {
            "method": "svd",
            "applied": "per_sample",
            "per_sample_key": COIL_COMPRESSION_KEY,
            "num_virtual_coils": str(self.num_virtual_coils),
            "calibration_lines": "full_fov"
            if self.calibration_lines is None
            else str(self.calibration_lines),
            "basis_solver": self.basis_solver,
        }
