"""``KeptMeasurementCheck``: a guard on a sample that kept its multi-coil measurement."""

from __future__ import annotations

from spectramr_io.subjects.mri.keys import COIL_MAPS_KEY, MEASURED_KSPACE_KEY, MEASUREMENT_GRID_KEY
from spectramr_io.subjects.transform import NativeStage, Transform

#: Repetition files the stored maps were estimated from, and whether the served record is one of
#: them: the repetitions of a group share the maps of its first.
MAPS_ESTIMATED_FROM_KEY: str = "coil_maps_estimated_from"
MAPS_INCLUDE_RECORD_KEY: str = "coil_maps_include_record"


class KeptMeasurementCheck(NativeStage, Transform):
    """Raises unless ``measured_kspace = mask * fft2c(sensitivity_complex * x)`` can still hold.

    It reads the measurement, its mask, the coil maps and ``measurement_grid``, and changes nothing.
    """

    _plane_stage = "KeptMeasurementCheck"

    def applied_record(self) -> dict[str, str]:
        """What the sample keeps, for provenance."""
        return {
            "keys": f"{MEASURED_KSPACE_KEY}, mask, {COIL_MAPS_KEY}, {MEASUREMENT_GRID_KEY}",
            "relation": "measured_kspace = mask * fft2c(sensitivity_complex * x) on measurement_grid",
            "maps_source": "the stored coil maps (validation dataset only)",
            "maps_repetitions": (
                "one map file per repetition group (<patient>_<contrast>); input_repetition "
                "maps come from the group's first repetition, so other repetitions carry its "
                f"maps; per record: {MAPS_ESTIMATED_FROM_KEY}, {MAPS_INCLUDE_RECORD_KEY}"
            ),
            "chain": "VAL",
        }
