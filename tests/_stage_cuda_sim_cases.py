"""Builders of the simulation stages' batch-contract cases (lane L9g)."""

from __future__ import annotations

NUFFT = {"kspace_key": "input", "keys": ["image"], "density_compensation": "radial",
         "dcf_iterations": 2, "grid_factor": 2, "kernel_width": 4, "kbwidth": 2.34,
         "precision_mode": "single", "im_size": [6, 6], "trajectory": "golden_angle",
         "trajectory_scale": 1.0}  # fmt: skip


def _project():
    import spectramr.data.plane.project as P

    return P


def _unwarp_artifact():
    import tempfile
    from pathlib import Path

    from spectramr.data.hardware_warp_artifacts import identity_artifact, write_artifact

    a = identity_artifact(min_degree=2, max_degree=3, ball_radius_mm=60.0, basis_points_per_axis=6,
                          unit_id="unit", software_version="v1", center_mm=(1.0, -2.0, 3.0))  # fmt: skip
    a["coeffs"] = [10.0 * (-1) ** i / len(a["coeffs"]) for i in range(len(a["coeffs"]))]
    return write_artifact(a, Path(tempfile.mkdtemp()) / "warp.json")


def _twin(chain):
    from spectramr.infrastructure.physics.digital_twin.levels import _NATIVE_STAGE_FLAGS
    from spectramr.infrastructure.physics.digital_twin.provider import TwinProvider
    from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator

    def make(size):
        flags = dict.fromkeys(_NATIVE_STAGE_FLAGS.values(), False)
        flags.update({_NATIVE_STAGE_FLAGS[s]: True for s in chain})
        return DigitalTwinSimulator(im_size=size, marker_type="none", mask_axis="phase",
                                    phase_encode_axis=-2, **flags)  # fmt: skip

    return _project().DigitalTwinDegradation(TwinProvider(make, size=(16, 12)), pe_axis="W")
