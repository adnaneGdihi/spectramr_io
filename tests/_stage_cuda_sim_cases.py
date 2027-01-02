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
            lambda: _project().ResolutionDegradation(fractions=[0.5], slice_thickness_mm_choices=[2.0], run_seed=13),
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

SFC = {"conformal_jacobian": True, "cortex_flatten_grid": True, "glm_design_matrix": True,
       "scanner_id": True, "site_id": True, "field_strength": True, "dc_alpha": 0.5,
       "conformal_map": "mobius", "conformal_mobius_alpha_re": 0.25, "conformal_mobius_alpha_im": -0.5}


def base_cases(real, shell, x):
    """The batch-contract cases of the non-simulation Subject stages."""
    import _heads_cases as H
    import spectramr_io as nat
    import torch
    from _device_parity import seed_specials
    from spectramr.data import plane as T

    B = H.B  # the contract test's batch size

    def _acquired():
        from spectramr.data.plane.project.acquired_measurement import AcquiredMeasurement

        k = x((4, 16, 12, 3), torch.complex64)
        k[..., 1::3, :] = 0
        return AcquiredMeasurement(-1), {"kspace": k}, {"phase_encode_axis": -1}, (), "kspace"

    def _rep():
        from spectramr.data.plane.project.complementary_rep_masking import ComplementaryRepMasking

        opts = {"acceleration": 4.0, "center_fraction": 0.08, "mode": "independent", "seed": 3,
                "pattern": "cartesian_1d"}  # fmt: skip
        e = {"input": x((2, 6, 40, 2)), "input_alt": x((1, 6, 40, 2), seed=1)}
        return ComplementaryRepMasking(**opts), e, opts, (), "input"

    def _znorm():
        from spectramr_io.subjects import intensity

        return intensity.ZNormalization()

    def shelled(name, opts, entries, arrays=(), image="input"):
        def build():
            return shell(name, opts), entries(), opts, arrays, image

        return build

    def _u8():
        return {"input": torch.randint(0, 256, (B, 1, 6, 5, 4), dtype=torch.uint8)}

    def _noise_power():
        # The host stage reads k-space-domain images, which a Python subject cannot hold; its stamp
        # is the host math's float32 (K,) array, as the stage writes it into the subject.
        import numpy as np

        def host(subject):
            subject["noise_power"] = np.array(
                [nat.noise_power_ref(subject["_a"].data.numpy())], dtype=np.float32)
            return subject

        entries = {"_a": x((3, 6, 5, 1), torch.complex64)}
        return host, entries, {"keys": ["_a"], "into": "noise_power"}, (), "_a"

    def _espirit():
        from spectramr.data.plane.project.espirit_sensitivity import ESPIRiTSensitivityTransform

        stage = ESPIRiTSensitivityTransform(acs_size=8, kernel_size=3, keys=("kspace",))
        return (stage, {"kspace": x((2, 12, 10, 1), torch.complex64)}, stage._plane_options(), (),
                "kspace")

    return {
        "AcquiredMeasurement": _acquired,
        "ComplementaryRepMasking": _rep,
        # The stage reads plain tensors only; `_img` is there because a Subject needs one image.
        "SfcConformalFmriKeys": shelled(
            "SfcConformalFmriKeys", SFC,
            lambda: {"input": x((2, 7, 5)), "target": x((2, 7, 5), torch.float64),
                     "_img": x((1, 4, 4, 4))},
            arrays=("input", "target")),
        "ZNormalization": real(_znorm),
        "Crop": real(lambda: T.Crop((1, 2, 0, 1, 1, 0))),
        "Pad": real(lambda: T.Pad((1, 2, 0, 1, 1, 0), padding_mode="maximum")),
        "CropOrPad": real(lambda: T.CropOrPad((6, 10, 5))),
        "CentredFit": shelled("CentredFit", {"key": "kspace", "order": [0, 1, 2], "shape": [3, 6, 9]},
                               lambda: {"input": x((1, 4, 4, 4)), "kspace": x((2, 7, 8),
                                                                               torch.complex64)},
                               arrays=("kspace",)),
        "FixedScale": shelled("FixedScale", {"keys": ["input"], "divisor": 255.0,
                                              "precision": "single", "compute": None}, _u8),
        "SelectMiddleSlice": shelled("SelectMiddleSlice", {"include": ["input"]},
                                      lambda: {"input": x((2, 6, 5, 7))}),
        "_EnsureMinimumSpatialSize": shelled(
            "_EnsureMinimumSpatialSize", {"min_size": [9, 5, 9]},
            lambda: {"input": x((2, 6, 5, 7)), "acquired_extent": torch.tensor([[6, 5, 7]] * B)},
            arrays=("acquired_extent",)),
        "SlabToChannel": shelled("SlabToChannel", {"include": ["input"],
                                                    "flatten_when": "depth_above_one"},
                                  lambda: {"input": x((2, 6, 5, 3))}),
        "ComplexToRealTransform": shelled(
            "ComplexToRealTransform",
            {"keys": ["input"], "interleave": True, "interleaved_dtype": "float32"},
            lambda: {"input": x((2, 6, 5, 3), torch.complex64)}),
        "CoordinateGridTransform": shelled(
            "CoordinateGridTransform", {"enabled": True, "normalize": True, "include_batch_dim": False},
            lambda: {"input": x((1, 6, 5, 3))}),
        "CoilSubset": shelled(
            "CoilSubset", {"keep": [0, 2], "reference": "full", "non_coil_keys": []},
            lambda: {"input": x((4, 6, 5, 3), torch.complex64),
                     "target": x((4, 6, 5, 3), torch.complex64, seed=1),
                     "noise_covariance": x((4, 4), torch.complex64, seed=2)},
            arrays=("noise_covariance",)),
        "CoilDropout": shelled(
            "CoilDropout", {"probability": 0.9, "min_coils": 1, "non_coil_keys": []},
            lambda: {"input": x((4, 6, 5, 3), torch.complex64)}),
        "_KSpaceToInputTransform": shelled(
            "_KSpaceToInputTransform", {},
            lambda: {"kspace": seed_specials(x((2, 6, 5, 1), torch.complex64))}, image="kspace"),
        "Sim2RankDegradationTransform": real(
            lambda: H.project().Sim2RankDegradationTransform(axis="gibbs", theta=0.5, phase_encode_axis=-1, run_seed=13),
            {"input": x((2, 16, 12, 1), torch.complex64)}),
        "Degrade": real(
            lambda: nat.Degrade("gibbs", 0.5, phase_encode_axis=-1, seed=13),
            {"input": x((2, 16, 12, 1), torch.complex64)}),
        "DigitalTwinDegradation": real(lambda: H.twin(("b0", "gibbs")), {"kspace": x((4, 16, 12, 1))},
                                        image="kspace"),
        "KeptMeasurementCheck": shelled(
            "KeptMeasurementCheck", {},
            lambda: {"measured_kspace": x((4, 8, 6, 2), torch.complex64),
                     "mask": torch.ones((B, 4, 8, 6, 2)),
                     "sensitivity_complex": x((4, 8, 6, 2), torch.complex64, seed=1)},
            image="measured_kspace"),
        "KSpaceTruncation": shelled(
            "KSpaceTruncation", {"size": [4, 3], "kspace_dataset": True},
            lambda: {"input": x((2, 8, 6, 2)), "kspace": x((2, 8, 6, 2), torch.complex64, seed=1),
                     "voxel_spacing_mm": torch.tensor([[1.0, 1.5]] * B)},
            arrays=("voxel_spacing_mm",)),
        "_ResampleToReferenceTransform": shelled(
            "_ResampleToReferenceTransform", {"name": "seg", "reference": "input", "crop_pad": True},
            lambda: {"input": x((1, 6, 5, 3)),
                     "seg": torch.randint(0, 4, (B, 1, 9, 4, 3), dtype=torch.int16)}),
        "Resample": real(lambda: T.Resample((1.3, 0.8, 2.1))),
        "Resize": real(lambda: T.Resize((7, 10, 5))),
        "NoiseGateTransform": shelled(
            "NoiseGateTransform", {"keys": ["input"], "threshold_percentile": 40.0, "mask_value": 0.0},
            lambda: {"input": torch.randint(0, 9, (B, 1, 5, 4, 3), dtype=torch.int16)}),
        "AcquiredNoisePower": _noise_power,
        "CoilWhitening": shelled(
            "CoilWhitening", {"source": "scan", "committed_cov": None, "non_coil": []},
            lambda: {"input": x((3, 6, 5, 2), torch.complex64),
                     "noise_covariance": torch.eye(3, dtype=torch.complex64).expand(B, 3, 3) * 2},
            arrays=("noise_covariance",)),
        "SVDCoilCompressionOnInput": shelled(
            "SVDCoilCompressionOnInput", {"num_virtual_coils": 2, "calibration_lines": None,
                                          "basis_solver": "svd", "non_coil": []},
            lambda: {"input": x((4, 6, 5, 2), torch.complex64)}),
        "CoilCombineTransform": shelled(
            "CoilCombineTransform", {"method": "rss_image", "keys": ["input"],
                                     "sensitivity_key": "sensitivity_complex", "channel_groups": 1,
                                     "real_input": "even_channels_are_pairs",
                                     "pairing": "slice_interleave", "mount": "chain",
                                     "precision": "single"},
            lambda: {"input": x((4, 8, 6, 2), torch.complex64)}),
        "ESPIRiTSensitivityTransform": _espirit,
        "ForegroundMaskExtractor": shelled(
            "ForegroundMaskExtractor", {"source_image": "input", "mask_name": "fg", "threshold": 0.1},
            lambda: {"input": x((2, 9, 8, 5))}),
        "DoubleAngleB1": shelled(
            "DoubleAngleB1", {"key": "input", "output": "b1_map", "layout": "bart_flip_layout",
                              "flip_deg": 60.0},
            lambda: {"input": x((4, 6, 5, 2)).abs() + 0.5}),
        "PhysicsInformedMasking": real(
            lambda: H.project().PhysicsInformedMasking(acceleration=4, mask_direction="y"),
            {"kspace": x((4, 16, 12, 1))}, image="kspace"),
        "RetrospectiveImageUndersampling": shelled(
            "RetrospectiveImageUndersampling",
            {"acceleration": 4.0, "center_fraction": 0.08, "mask_type": "equispaced",
             "image_key": "input"},
            lambda: {"input": x((2, 16, 12, 2)).abs()}),
        "KSpaceNormalizationTransform": shelled(
            "KSpaceNormalizationTransform",
            {"percentile": 0.99, "eps": 1e-6, "log_scaling": True, "center_fraction": None,
             "scale_domain": "kspace", "phase_encode_axis": None, "scale_reference": "target",
             "patch_dims": "owner_magnitude_shape"},
            lambda: {"kspace": x((2, 8, 6, 1), torch.complex64)}, image="kspace"),
    }  # fmt: skip
