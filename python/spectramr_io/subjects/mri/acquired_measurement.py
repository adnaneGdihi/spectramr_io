"""``AcquiredMeasurement``: k-space that the scanner already undersampled, taken as the measurement."""

from __future__ import annotations

from spectramr_io import _native as native
from spectramr_io.subjects.transform import NativeStage, Transform


class AcquiredMeasurement(NativeStage, Transform):
    """``input`` and ``measured_kspace`` become the subject's own k-space; ``mask`` its acquired lines.

    A line counts as acquired when its magnitude, summed over the coils and the readout, is above
    zero. ``phase_encode_axis`` is the dimension of the ``(H, W)`` plane that the lines index:
    -1 or -2.
    """

    _plane_stage = "AcquiredMeasurement"

    def __init__(self, phase_encode_axis: int | None, **kwargs) -> None:
        super().__init__(**kwargs)
        native.plane_project_check(self._plane_stage, {"phase_encode_axis": phase_encode_axis})
        self.phase_encode_axis = phase_encode_axis
        self.args_names = ["phase_encode_axis"]

    def applied_record(self) -> dict[str, str]:
        """What the stage did, for provenance."""
        return {
            "mask_source": "acquired_pe_support of the file's multi-coil k-space (before combine)",
            "lines_along": "phase_encode",
            "phase_encode_axis": str(self.phase_encode_axis),
            "retrospective_undersampling": "none (the file is the measurement)",
            "target": "not ground truth: an acquired input has none",
            "chain": "VAL",
        }
