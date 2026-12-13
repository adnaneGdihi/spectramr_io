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


def cases(real, shell, x):
    """The simulation stages' contract cases, built with the contract test's own helpers."""
    return {
        "NonCartesianSimulationTransform": real(
            lambda: _project().NonCartesianSimulationTransform(pattern="radial", acceleration=4.0),
            {"input": x((2, 16, 12, 1))}),
        "MRFSpiralTrajectorySimulation": real(
            lambda: _project().MRFSpiralTrajectorySimulation(schedule="golden_angle", n_timepoints=20,
                                                             seed=3, frames_per_input=6),
            {"input": x((2, 16, 16, 1))}),
        "SliceProfileTransform": real(
            lambda: _project().SliceProfileTransform(slice_thickness_mm=2.0, decimate=True),
            {"input": x((2, 6, 5, 7)), "target": x((2, 6, 5, 7), seed=1)}),
        "ResolutionDegradation": real(
            lambda: _project().ResolutionDegradation(fractions=[0.5], slice_thickness_mm_choices=[2.0]),
            {"input": x((2, 8, 6, 5))}),
        "RandomB0Distortion": real(lambda: _project().RandomB0Distortion(max_displacement=2.0, p=1.0),
                                    {"input": x((2, 9, 8, 3))}),
        "HardwareUnwarp": real(lambda: _project().HardwareUnwarp(_unwarp_artifact()),
                                {"input": x((2, 5, 4, 3))}),
        "SimulateULFFromQMaps": real(
            lambda: _project().SimulateULFFromQMaps(3.0, run_seed=7),
            {"pd": x((1, 8, 6, 2)).abs(), "t1": x((1, 8, 6, 2)).abs() * 100 + 500,
             "t2": x((1, 8, 6, 2)).abs() * 10 + 50}),
        "NufftAdjointRecon": lambda: (shell("NufftAdjointRecon", NUFFT), {"input": x((4, 8, 6, 1))},
                                      NUFFT, (), "input"),
    }  # fmt: skip
