"""``NoiseGateTransform`` (Rust ``transforms::project::noise_gate``)."""

from __future__ import annotations

from collections.abc import Sequence

from spectramr_io import _native as native
from spectramr_io.subjects.transform import NativeStage, Transform

__all__ = ["NOISE_GATE_MASK_VALUE", "NOISE_GATE_PERCENTILE", "NoiseGateTransform"]

#: Percentile of the magnitude below which a voxel counts as background noise.
NOISE_GATE_PERCENTILE = 5.0

#: Value a gated voxel is set to.
NOISE_GATE_MASK_VALUE = 0.0


class NoiseGateTransform(NativeStage, Transform):
    """Set the voxels of ``keys`` at or below that percentile of their magnitude to ``mask_value``."""

    _plane_stage = "NoiseGateTransform"

    def __init__(
        self,
        keys: Sequence[str],
        threshold_percentile: float = NOISE_GATE_PERCENTILE,
        mask_value: float = NOISE_GATE_MASK_VALUE,
    ) -> None:
        super().__init__()
        native.plane_project_check(
            "NoiseGateTransform",
            {
                "keys": list(keys),
                "threshold_percentile": threshold_percentile,
                "mask_value": mask_value,
            },
        )
        self.keys = tuple(keys)
        self.threshold_percentile = threshold_percentile
        self.mask_value = mask_value
