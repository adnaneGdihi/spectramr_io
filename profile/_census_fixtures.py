"""Options and shapes of each stage-table row for ``stage_census.py``.

A row is built from exactly these options (the build's ``Spec`` refuses an unknown or missing
one), so a row absent here reports which option it needs. Values follow each Python shell's
``_plane_options()`` defaults; shapes are ``mc2d`` (16-coil complex slice), ``real2d`` and
``vol3d``. ``SEL`` is the include/exclude pair every selecting stage reads.
"""

from __future__ import annotations

import numpy as np

SEL = {"include": None, "exclude": None}
INTERP = {"image_interpolation": "linear", "label_interpolation": "nearest"}
R2 = ["real2d"]
R23 = ["real2d", "vol3d"]
MC = ["mc2d"]
ALL = ["mc2d", "real2d", "vol3d"]


def f(shapes, **options):
    return {"options": options, "shapes": shapes}


FIXTURES: dict[str, dict] = {
    # torchio stock intensity
    "ZNormalization": f(R23, masked=False, **SEL),
    "RescaleIntensity": f(
        R23, percentiles=(0.5, 99.5), out_min_max=(0.0, 1.0), in_min_max=None, masked=False, **SEL
    ),
    "Noise": f(R23, mean=0.0, std=0.1, seed=7, invert=False, **SEL),
    "RandomNoise": f(R23, mean_range=(0.0, 0.0), std_range=(0.0, 0.25), record=False, **SEL),
    "Gamma": f(R23, gamma=0.8, invert=False, **SEL),
    "RandomGamma": f(R23, log_gamma_range=(-0.3, 0.3), record=False, **SEL),
    "BiasField": f(R23, coefficients=[0.1] * 20, order=3, invert=False, **SEL),
    "RandomBiasField": f(R23, coefficients_range=(-0.5, 0.5), order=3, record=False, **SEL),
    "Blur": f(R23, std=(1.0, 1.0, 1.0), **SEL),
    "RandomBlur": f(R23, std_ranges=(0.0, 2.0, 0.0, 2.0, 0.0, 2.0), record=False, **SEL),
    "Ghosting": f(R23, num_ghosts=6, axis=0, intensity=0.7, restore=None, **SEL),
    "RandomGhosting": f(
        R23,
        num_ghosts_range=(4, 10),
        axes=(0, 1, 2),
        intensity_range=(0.5, 1.0),
        restore=None,
        record=False,
        **SEL,
    ),
    "Spike": f(R23, spikes_positions=[[0.1, 0.2, 0.0]], intensity=2.0, invert=False, **SEL),
    "RandomSpike": f(R23, num_spikes_range=(1, 1), intensity_range=(1.0, 3.0), record=False, **SEL),
    # torchio stock spatial
    "Flip": f(ALL, axes=(0,), **SEL),
    "RandomFlip": f(ALL, axes=(0, 1, 2), flip_probability=1.0, record=False, **SEL),
    "Crop": f(R23, bounds=(0, 0, 16, 16, 0, 0), **SEL),
    "Pad": f(R23, bounds=(0, 0, 16, 16, 0, 0), padding_mode=0, **SEL),
    "CropOrPad": f(
        R23,
        target=(256, 256, 1),
        units="voxels",
        only_crop=False,
        only_pad=False,
        location="center",
        padding_mode=0,
        mask_name=None,
        record=False,
        **SEL,
    ),
    "Resample": f(
        R23,
        target=("spacing", (2.0, 2.0, 1.0)),
        skip=None,
        scalars_only=False,
        antialias=False,
        **INTERP,
        **SEL,
    ),
    "Resize": f(R23, target_shape=(256, 256, 1), record=False, **INTERP, **SEL),
    "RandomAnisotropy": f(
        R23,
        axes=(0, 1),
        downsampling_range=(1.5, 5.0),
        image_interpolation="linear",
        scalars_only=True,
        record=False,
        **SEL,
    ),
    "Affine": f(
        R23,
        scales=(1.1, 1.1, 1.0),
        degrees=(0.0, 0.0, 10.0),
        translation=(2.0, 2.0, 0.0),
        use_image_center=False,
        invert_transform=False,
        default_pad_value="minimum",
        default_pad_label=0,
        check_shape=True,
        **INTERP,
        **SEL,
    ),
    "RandomAffine": f(
        R23,
        scales=(0.9, 1.1, 0.9, 1.1, 1.0, 1.0),
        degrees=(0.0, 0.0, 0.0, 0.0, -10.0, 10.0),
        translation=(0.0,) * 6,
        isotropic=False,
        center="image",
        default_pad_value="minimum",
        default_pad_label=0,
        check_shape=True,
        record=False,
        **INTERP,
        **SEL,
    ),
    "ElasticDeformation": f(
        R23,
        control_points=np.full((7, 7, 7, 3), 0.5),
        max_displacement=(7.5, 7.5, 7.5),
        invert_transform=False,
        **INTERP,
        **SEL,
    ),
    "RandomElasticDeformation": f(
        R23,
        num_control_points=(7, 7, 7),
        max_displacement=(7.5, 7.5, 7.5),
        num_locked_borders=2,
        record=False,
        **INTERP,
        **SEL,
    ),
    # source scaling and layout
    "CentredFit": f(R2, key="input", order=(0, 1, 2, 3)),
    "FixedScale": f(R2, keys=("input",), divisor=4096.0, precision="single", compute=None),
    "UnitRange": f(R2, keys=("input",), units="normalized"),
    "ConcatRole": f(R2, keys=("input", "target"), into="stacked"),
    "ContrastViews": f(R2, key="input", pair="_pair", into=("input", "target")),
    "StampAcquiredExtent": f(ALL),
    "RefuseSpatialAugmentationOfPaddedSlice": f(R2),
    "_NoOpTransform": f(ALL),
    "_SyncSubjectAttributes": f(R2),
    "_KSpaceToInputTransform": f(MC),
    "EnsureSpatialConsistency": f(R2, reference_affine=np.eye(4)),
    # coils
    "CoilSubset": f(MC, keep=list(range(8)), reference="input", non_coil_keys=("target",)),
    "CoilDropout": f(MC, probability=0.2, min_coils=2, non_coil_keys=("target",)),
    "CoilWhitening": f(
        MC,
        source="committed",
        committed_cov=np.eye(16, dtype=np.complex64).view(np.float32).ravel().astype(np.float64),
        non_coil=("target",),
    ),
    "CoilCombineTransform": f(
        MC,
        method="rss",
        keys=("input",),
        real_input="refuse",
        pairing="slice_interleave",
        mount="chain",
        precision="single",
        sensitivity_key="sensitivity_complex",
        channel_groups=1,
    ),
    "SVDCoilCompressionOnInput": f(
        MC, num_virtual_coils=8, calibration_lines=None, basis_solver="svd", non_coil=("target",)
    ),
    "ESPIRiTSensitivityTransform": f(
        MC, acs_size=36, kernel_size=6, eigen_threshold=0.95, keys=("input",), strict=False
    ),
    "DoubleAngleB1": f(R2, key="input", output="b1", layout="stacked"),
    # normalisation
    "ImageNormalizationTransform": f(
        ALL,
        strategy="percentile",
        eps=1e-8,
        out_range=(0.0, 1.0),
        percentile=0.99,
        clamp=True,
        min_scale=0.0,
        source="input",
        zero_std="refuse",
        magnitude="abs",
    ),
    "KSpaceNormalizationTransform": f(
        MC,
        percentile=0.99,
        eps=1e-8,
        log_scaling=False,
        center_fraction=None,
        scale_domain="kspace",
        phase_encode_axis=-1,
        scale_reference="input",
        patch_dims="spatial",
    ),
    "NoiseGateTransform": f(R23, keys=("input",), threshold_percentile=5, mask_value=0.0),
    "ForegroundMaskExtractor": f(R23, source_image="input", mask_name="mask", threshold=0.1),
    # undersampling and k-space
    "RetrospectiveImageUndersampling": f(
        R2, acceleration=4.0, center_fraction=0.08, mask_type="random", image_key="input"
    ),
    "AcquiredMeasurement": f(MC, phase_encode_axis=-1),
    "KeptMeasurementCheck": f(MC),
    "KSpaceTruncation": f(MC, size=(256, 256), kspace_dataset=True),
    "PhysicsSynchronization": f(MC, source_key="target", kspace_key="kspace"),
    "ScoutAcquisitionTransform": f(R2, scout_resolution=(64, 64), domain="image", keys=("input",)),
    "ComplementaryRepMasking": f(
        MC,
        acceleration=4.0,
        center_fraction=0.08,
        mode="complementary",
        seed=0,
        pattern="cartesian_1d",
    ),
    "MetaTaskUndersample": f(MC, acceleration=4.0),
    # temporal and layout
    "PhaseShiftTransform": f(MC, max_shift=4, image_keys=("input",), include_zero=False),
    "TemporalFlipTransform": f(MC, p=1.0, image_keys=("input",)),
    "FrameDropoutTransform": f(MC, dropout_rate=0.2, image_keys=("input",), only_input=True),
    "SlabToChannel": f(["vol3d"], include=("input",), flatten_when="depth_above_one"),
    "SelectMiddleSlice": f(["vol3d"], include=("input",)),
    "ComplexToRealTransform": f(MC, keys=("input",), interleave=True, interleaved_dtype="float32"),
    "_EnsureMinimumSpatialSize": f(R2, min_size=(352, 352, 1)),
    "CoordinateGridTransform": f(R2, enabled=True, normalize=True, include_batch_dim=False),
    # project augmentations and degradations
    "RandomBrightness": f(R23, brightness_range=(0.8, 1.2), **SEL),
    "RandomContrast": f(R23, contrast_range=(0.8, 1.2), **SEL),
    "RandomRicianNoise": f(R23, noise_level=0.05, **SEL),
    "SyntheticMarkerTransform": f(
        R2, num_markers=3, sigma_px=2.0, amplitude=1.0, seed=None, run_seed=0
    ),
    "SyntheticLesionTransform": f(
        R23,
        d_rho=0.2,
        d_t1=0.2,
        d_t2=0.2,
        n_lesions=2,
        radius_voxels=(3, 8),
        intensity_jitter=0.1,
        keys=("input",),
        require_tissue_params=False,
        seed=None,
        run_seed=0,
    ),
    "GraphEncodingTransform": f(
        R2, k_neighbors=8, max_nodes=1024, normalize_coords=True, run_seed=0
    ),
    "JointKSpaceImageRotation": f(
        MC,
        group="SO2",
        angle_distribution="uniform",
        max_shift_px=0,
        seed=None,
        run_seed=0,
        include_keys=("input", "kspace"),
    ),
    "RandomB0Distortion": f(R23, max_displacement=3.0, **SEL),
    "RandomMotionBlur": f(
        R23, motion_intensity=0.5, blur_kernel_size=7, instance_key="input", **SEL
    ),
    "HomomorphicBiasFieldDecomposition": f(
        R23,
        epsilon=1e-6,
        smoothness=30.0,
        kernel_size=31,
        image_key="input",
        store_bias_key="bias",
        store_anatomy_key="anatomy",
        enabled=True,
    ),
    "HomomorphicBiasFieldCorrection": f(
        R23,
        smoothness=30.0,
        kernel_size=31,
        foreground_fraction=0.1,
        image_key="input",
        store_bias_key="bias",
    ),
    "PhaseResidualTransform": f(R2, kernel_size=5, keys=("input",), output_key="phase_residual"),
    "SliceProfileTransform": f(
        ["vol3d"],
        profile="gauss",
        slice_thickness_mm=3.0,
        kernel_length=9,
        decimate=False,
        z_axis=2,
        keys=("input",),
    ),
    "ResolutionDegradation": f(
        R23, fractions=(0.5, 0.5), thicknesses=(), profile="gauss", keys=("input",), run_seed=0
    ),
    "SmartGeometricStandardization": f(R23, target_shape=(256, 256)),
    # repetition and pairing
    "RepetitionAverage": f(R2, mode="mean", key="input", count="_count"),
    "RepetitionLayout": f(R2, keys=("input",), combine="_combine", precision_mode="single"),
    "AcquiredNoisePower": f(MC, keys=("kspace",), into="noise_power"),
    "Sim2RankDegradationTransform": f(
        ["mc2d", "real2d"],
        axis="complex_gaussian",
        theta=(0.6, 0.6),
        phase_encode_axis=-1,
        source="physics_registry",
        seeding="per_sample",
        axis_kwargs={},
        input_keys=None,
        run_seed=0,
        parse_input=False,
    ),
    "DigitalTwinDegradation": f(
        ["mc2d", "real2d"],
        seeding="per_sample",
        degradation_only=True,
        pe_axis="W",
        plan_levels={},
        plan_stages=[("noise", 1.0)],
        run_seed=0,
    ),
}
