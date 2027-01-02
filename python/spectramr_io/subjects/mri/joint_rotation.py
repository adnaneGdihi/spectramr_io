"""``JointKSpaceImageRotation`` as a Rust stage (``transforms::project::joint_rotation``). The
angle and the SE2 shift are drawn per sample from Philox streams keyed as the owner's generator, so
they match in distribution only; given the owner's element the rotation agrees within the grid's
rounding (float64 and complex128 computed in float32; float16 refused by name)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from spectramr_io.subjects.transform import NativeStage, Transform

__all__ = ["SUPPORTED_GROUPS", "JointKSpaceImageRotation", "joint_rotation_options"]

#: Groups ``JointKSpaceImageRotation`` draws from.
SUPPORTED_GROUPS = ("SO2", "SE2")


def joint_rotation_options(
    angle_distribution: str,
    num_samples: int,
    group: str,
    max_shift_px: int,
    seed: int | None,
    run_seed: int | None,
    include_keys: Sequence[str],
) -> dict[str, Any]:
    """``JointKSpaceImageRotation``'s attributes; raises on an unsupported distribution or group."""
    if angle_distribution != "uniform":
        raise ValueError(
            f"Unsupported angle_distribution '{angle_distribution}'. Only 'uniform' is implemented."
        )
    if group not in SUPPORTED_GROUPS:
        raise ValueError(f"Unsupported group '{group}'. Expected one of {SUPPORTED_GROUPS}.")
    return {
        "angle_distribution": angle_distribution,
        "num_samples": int(num_samples),
        "group": group,
        "max_shift_px": int(max_shift_px),
        "seed": seed,
        "run_seed": run_seed,
        "include_keys": tuple(include_keys),
    }


class JointKSpaceImageRotation(NativeStage, Transform):
    _plane_stage = "JointKSpaceImageRotation"

    def __init__(
        self,
        angle_distribution: str = "uniform",
        num_samples: int = 8,
        group: str = "SO2",
        max_shift_px: int = 4,
        seed: int | None = None,
        run_seed: int | None = None,
        include_keys: tuple[str, ...] = ("input", "target", "mri"),
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        declared = joint_rotation_options(
            angle_distribution, num_samples, group, max_shift_px, seed, run_seed, include_keys
        )
        self._declared = tuple(declared)
        for name, value in declared.items():
            setattr(self, name, value)

    def _plane_options(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self._declared if name != "num_samples"}
