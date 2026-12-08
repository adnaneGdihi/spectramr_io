//! Every stage kind the plane builds from a transform object: the name a class declares in
//! `_plane_stage` (or the registry name some shells pass), its `StageKind` and, where listed, the
//! option names the stage serves: a plan's declared options outside the list are refused, and a
//! project shell's constructor check (`plane_project_check`) accepts no other name. The dispatch
//! in `py/classes/stage_args*` matches on `StageKind` after one lookup here, the constructor check
//! reads the options, and `plane_table()` lists the rows, so a name lives once. `TREES` and `PYTHON_STEPS` are the classes the tree builder (`py/classes/stages.rs`) hosts
//! without a stage: containers, and steps whose work is Python by design.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageKind {
    ZNormalization,
    RescaleIntensity,
    Noise,
    RandomNoise,
    Gamma,
    RandomGamma,
    BiasField,
    RandomBiasField,
    Blur,
    RandomBlur,
    Ghosting,
    RandomGhosting,
    Spike,
    RandomSpike,
    Flip,
    RandomFlip,
    Crop,
    Pad,
    CropOrPad,
    Resample,
    Resize,
    RandomAnisotropy,
    Affine,
    RandomAffine,
    ElasticDeformation,
    RandomElasticDeformation,
    StampAcquiredExtent,
    RefuseSpatialAugmentationOfPaddedSlice,
    NoOpTransform,
    SyncSubjectAttributes,
    KSpaceToInputTransform,
    EnsureSpatialConsistency,
    CoilSubset,
    CoilDropout,
    CoilWhitening,
    CoilCombineTransform,
    ImageNormalizationTransform,
    KSpaceNormalizationTransform,
    NoiseGateTransform,
    RetrospectiveImageUndersampling,
    AcquiredMeasurement,
    ESPIRiTSensitivityTransform,
    KeptMeasurementCheck,
    KSpaceTruncation,
    PhysicsInformedMasking,
    PhysicsSynchronization,
    ScoutAcquisitionTransform,
    SVDCoilCompressionOnInput,
    ComplementaryRepMasking,
    ForegroundMaskExtractor,
    PhaseShiftTransform,
    TemporalFlipTransform,
    FrameDropoutTransform,
    SlabToChannel,
    SelectMiddleSlice,
    ComplexToRealTransform,
    EnsureMinimumSpatialSize,
    CoordinateGridTransform,
    RandomBrightness,
    RandomContrast,
    RandomRicianNoise,
    SyntheticMarkerTransform,
    SyntheticLesionTransform,
    GraphEncodingTransform,
    JointKSpaceImageRotation,
    OperatorConsistentAugmentation,
    HardwareUnwarp,
    SimulateULFFromQMaps,
    NonCartesianSimulationTransform,
    MRFSpiralTrajectorySimulation,
    BundleMultiEcho,
    ResampleToReferenceTransform,
    RandomB0Distortion,
    RandomMotionBlur,
    HomomorphicBiasFieldDecomposition,
    HomomorphicBiasFieldCorrection,
    PhaseResidualTransform,
    SliceProfileTransform,
    ResolutionDegradation,
    SmartGeometricStandardization,
    Sim2RankDegradation,
    DigitalTwinDegradation,
    MetaTaskUndersample,
}

use StageKind as K;

type Options = Option<&'static [&'static str]>;

#[rustfmt::skip]
pub const STAGES: [(&str, StageKind, Options); 97] = [
    ("ZNormalization", K::ZNormalization, None),
    ("RescaleIntensity", K::RescaleIntensity, None),
    ("Noise", K::Noise, None),
    ("RandomNoise", K::RandomNoise, None),
    ("Gamma", K::Gamma, None),
    ("RandomGamma", K::RandomGamma, None),
    ("BiasField", K::BiasField, None),
    ("RandomBiasField", K::RandomBiasField, None),
    ("Blur", K::Blur, None),
    ("RandomBlur", K::RandomBlur, None),
    ("Ghosting", K::Ghosting, None),
    ("RandomGhosting", K::RandomGhosting, None),
    ("Spike", K::Spike, None),
    ("RandomSpike", K::RandomSpike, None),
    ("Flip", K::Flip, None),
    ("RandomFlip", K::RandomFlip, None),
    ("Crop", K::Crop, None),
    ("Pad", K::Pad, None),
    ("CropOrPad", K::CropOrPad, None),
    ("Resample", K::Resample, None),
    ("Resize", K::Resize, None),
    ("RandomAnisotropy", K::RandomAnisotropy, None),
    ("Affine", K::Affine, None),
    ("RandomAffine", K::RandomAffine, None),
    ("ElasticDeformation", K::ElasticDeformation, None),
    ("RandomElasticDeformation", K::RandomElasticDeformation, None),
    ("StampAcquiredExtent", K::StampAcquiredExtent, None),
    ("RefuseSpatialAugmentationOfPaddedSlice", K::RefuseSpatialAugmentationOfPaddedSlice, None),
    ("_NoOpTransform", K::NoOpTransform, None),
    ("_SyncSubjectAttributes", K::SyncSubjectAttributes, None),
    ("_KSpaceToInputTransform", K::KSpaceToInputTransform, None),
    ("EnsureSpatialConsistency", K::EnsureSpatialConsistency, None),
    ("CoilSubset", K::CoilSubset, Some(&["keep", "reference"])),
    ("CoilDropout", K::CoilDropout, Some(&["probability", "min_coils"])),
    ("CoilWhitening", K::CoilWhitening, Some(&["source", "dataset_type", "m4raw"])),
    ("CoilCombineTransform", K::CoilCombineTransform, Some(&["method", "keys", "sensitivity_key", "channel_groups"])),
    ("ImageNormalizationTransform", K::ImageNormalizationTransform, None),
    ("KSpaceNormalizationTransform", K::KSpaceNormalizationTransform, None),
    ("NoiseGateTransform", K::NoiseGateTransform, Some(&["keys", "threshold_percentile", "mask_value"])),
    ("RetrospectiveImageUndersampling", K::RetrospectiveImageUndersampling, Some(&["acceleration", "center_fraction", "mask_type", "image_key", "target_key"])),
    ("AcquiredMeasurement", K::AcquiredMeasurement, Some(&["phase_encode_axis"])),
    ("ESPIRiTSensitivityTransform", K::ESPIRiTSensitivityTransform, Some(&["acs_size", "kernel_size", "eigen_threshold", "keys", "strict", "cache_max_mb", "loader_chain"])),
    ("KeptMeasurementCheck", K::KeptMeasurementCheck, None),
    ("KSpaceTruncation", K::KSpaceTruncation, None),
    ("PhysicsInformedMasking", K::PhysicsInformedMasking, None),
    ("PhysicsSynchronization", K::PhysicsSynchronization, Some(&["source_key", "kspace_key", "fft_norm"])),
    ("ScoutAcquisitionTransform", K::ScoutAcquisitionTransform, Some(&["scout_resolution", "domain", "keys"])),
    ("SVDCoilCompressionOnInput", K::SVDCoilCompressionOnInput, Some(&["num_virtual_coils", "calibration_lines", "basis_solver"])),
    ("ComplementaryRepMasking", K::ComplementaryRepMasking, Some(&["acceleration", "center_fraction", "mode", "seed", "pattern"])),
    ("ForegroundMaskExtractor", K::ForegroundMaskExtractor, None),
    ("PhaseShiftTransform", K::PhaseShiftTransform, None),
    ("TemporalFlipTransform", K::TemporalFlipTransform, None),
    ("FrameDropoutTransform", K::FrameDropoutTransform, None),
    ("SlabToChannel", K::SlabToChannel, None),
    ("SelectMiddleSlice", K::SelectMiddleSlice, None),
    ("ComplexToRealTransform", K::ComplexToRealTransform, None),
    ("_EnsureMinimumSpatialSize", K::EnsureMinimumSpatialSize, None),
    ("CoordinateGridTransform", K::CoordinateGridTransform, None),
    ("RandomBrightness", K::RandomBrightness, None),
    ("RandomContrast", K::RandomContrast, None),
    ("RandomRicianNoise", K::RandomRicianNoise, None),
    ("SyntheticMarkerTransform", K::SyntheticMarkerTransform, Some(&["num_markers", "sigma_px", "amplitude", "seed", "run_seed"])),
    ("SyntheticLesionTransform", K::SyntheticLesionTransform, Some(&["lesion_type", "n_lesions", "radius_voxels", "intensity_jitter", "keys", "require_tissue_params", "seed", "run_seed"])),
    ("GraphEncodingTransform", K::GraphEncodingTransform, None),
    ("JointKSpaceImageRotation", K::JointKSpaceImageRotation, None),
    ("OperatorConsistentAugmentation", K::OperatorConsistentAugmentation, None),
    ("HardwareUnwarp", K::HardwareUnwarp, None),
    ("SimulateULFFromQMaps", K::SimulateULFFromQMaps, Some(&["b0_source", "b0_target", "rho_map", "t1_map", "t2_map", "output_image", "render_target", "target_image", "beta", "gamma_t2", "tr", "te", "enable_noise", "enable_emi", "enable_gnl", "enable_maxwell", "run_seed"])),
    ("NonCartesianSimulationTransform", K::NonCartesianSimulationTransform, None),
    ("MRFSpiralTrajectorySimulation", K::MRFSpiralTrajectorySimulation, Some(&["schedule", "n_timepoints", "seed", "frames_per_input", "n_interleaves", "dcf_iterations"])),
    ("BundleMultiEcho", K::BundleMultiEcho, Some(&["echoes", "compute", "te_len", "validate"])),
    ("_ResampleToReferenceTransform", K::ResampleToReferenceTransform, Some(&["name", "reference", "crop_pad"])),
    ("RandomB0Distortion", K::RandomB0Distortion, None),
    ("RandomMotionBlur", K::RandomMotionBlur, None),
    ("HomomorphicBiasFieldDecomposition", K::HomomorphicBiasFieldDecomposition, Some(&["smoothness", "kernel_size"])),
    ("HomomorphicBiasFieldCorrection", K::HomomorphicBiasFieldCorrection, Some(&["smoothness", "kernel_size", "foreground_fraction"])),
    ("PhaseResidualTransform", K::PhaseResidualTransform, Some(&["kernel_size", "keys", "output_key"])),
    ("SliceProfileTransform", K::SliceProfileTransform, Some(&["profile", "slice_thickness_mm", "kernel_length", "decimate", "z_axis", "keys"])),
    ("ResolutionDegradation", K::ResolutionDegradation, Some(&["fractions"])),
    ("SmartGeometricStandardization", K::SmartGeometricStandardization, None),
    ("Sim2RankDegradationTransform", K::Sim2RankDegradation, Some(&["axis", "theta", "phase_encode_axis", "source", "seeding", "axis_kwargs", "input_keys", "run_seed"])),
    ("DigitalTwinDegradation", K::DigitalTwinDegradation, None),
    ("MetaTaskUndersample", K::MetaTaskUndersample, Some(&["acceleration"])),
    ("coil_whitening", K::CoilWhitening, None),
    ("svd_coil_compression", K::SVDCoilCompressionOnInput, None),
    ("complementary_rep_masking", K::ComplementaryRepMasking, None),
    ("foreground_mask", K::ForegroundMaskExtractor, None),
    ("slab_to_channel", K::SlabToChannel, None),
    ("select_middle_slice", K::SelectMiddleSlice, None),
    ("synthetic_marker", K::SyntheticMarkerTransform, None),
    ("synthetic_lesion", K::SyntheticLesionTransform, None),
    ("graph_encoding", K::GraphEncodingTransform, None),
    ("joint_rotation", K::JointKSpaceImageRotation, None),
    ("operator_consistent_augmentation", K::OperatorConsistentAugmentation, None),
    ("hardware_unwarp", K::HardwareUnwarp, None),
    ("simulate_ulf_from_qmaps", K::SimulateULFFromQMaps, None),
    ("mrf_spiral_trajectory_sim", K::MRFSpiralTrajectorySimulation, None),
];

/// The containers whose members are stages of their own.
pub const TREES: [&str; 3] = ["Compose", "OneOf", "TracedCompose"];

/// The plane classes that run their owner's Python by design (a sidecar read, the logger, a
/// user callable).
pub const PYTHON_STEPS: [&str; 4] = [
    "Lambda",
    "LoadAcquisitionMetadata",
    "LoadDWIMetadata",
    "_ValDebugStats",
];

/// The kind `name` names; None for a name no stage serves.
pub fn lookup(name: &str) -> Option<StageKind> {
    STAGES
        .iter()
        .find(|(n, _, _)| *n == name)
        .map(|(_, k, _)| *k)
}

/// The options `name`'s constructor check accepts; None for a kind with no declared check.
pub fn options(name: &str) -> Options {
    STAGES
        .iter()
        .find(|(n, _, _)| *n == name)
        .and_then(|(_, _, o)| *o)
}

/// The kind of `name` when Rust checks its constructor's options.
pub fn checked(name: &str) -> Option<StageKind> {
    options(name).and(lookup(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique_and_disjoint_from_trees_and_python_steps() {
        let mut seen = std::collections::BTreeSet::new();
        for n in STAGES.iter().map(|r| r.0).chain(TREES).chain(PYTHON_STEPS) {
            assert!(seen.insert(n), "{n} listed twice");
        }
        assert_eq!(checked("CoilDropout"), Some(K::CoilDropout));
        assert_eq!(checked("coil_whitening"), None);
        assert_eq!(lookup("coil_whitening"), Some(K::CoilWhitening));
        assert_eq!(lookup("Compose"), None);
    }
}
