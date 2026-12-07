"""The degrade tests' one list of ops that require the geometry's ``voxel_mm`` input."""

from __future__ import annotations

#: The ported ops whose owner is a ``VoxelSliceKernel`` (checked against the registry by
#: ``test_degrade_catalogue.test_every_ported_voxel_op_requires_voxel_mm``).
VOXEL_AXES = frozenset(
    {
        "respiratory_motion",
        "local_intermittent_motion",
        "b0_drift",
        "gradient_delay",
        "mechanical_vibration",
        "b1_transmit",
        "dielectric_b1",
        "metal_artifact",
        "flow_voids",
        "gradwarp_residual",
        "gradient_scaling_drift",
        "imperfect_inversion",
        "imperfect_fat_sat",
        "sar_limited_flip",
        "gfactor_noise",
        "pi_residual_aliasing",
    }
)


def with_voxel(axis: str, kw: dict) -> dict:
    """``kw`` with ``inputs={"voxel_mm": None}`` (the owners' unknown voxel) for a voxel op."""
    if axis in VOXEL_AXES:
        kw.setdefault("inputs", {"voxel_mm": None})
    return kw
