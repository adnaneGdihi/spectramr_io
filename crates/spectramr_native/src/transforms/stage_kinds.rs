//! Every stage the plane builds from a transform object, declared once by `stages!`: the name a
//! class gives in `_plane_stage`, its `StageKind` and the
//! options it serves. A plan's declared options outside the spec are refused, and a project
//! shell's constructor check (`plane_project_check`) accepts no other name. A `built` row names a
//! `StageSpec` whose `build(&Args)` makes the stage from its options alone; the other rows are
//! still made from the transform's attributes by `py/classes/stage_args*`, which match on the
//! row's `StageKind`. `plane_table()` lists the rows, so a name lives once. `TREES` and
//! `PYTHON_STEPS` are the classes the tree builder (`py/classes/stages.rs`) hosts without a stage:
//! containers, and steps whose work is Python by design.

use super::super::core::refusal::Refusal;
use super::super::sample::args::{Args, Opt, Spec, unknown_option};
use super::project::acquired::AcquiredMeasurement as Acquired;
use super::project::b0_distortion::B0Distortion;
use super::project::bookkeeping::EnsureSpatialConsistency as SpatialConsistency;
use super::project::bookkeeping::{
    KSpaceToInput, NoOp, RefuseSpatialAugmentationOfPaddedSlice, StampAcquiredExtent,
    SyncSubjectAttributes,
};
use super::project::checks::{
    AcquiredMeasurementCheck, CoilDropoutCheck, NoiseGateTransformCheck, OptionCheck,
    PhaseResidualTransformCheck, PhysicsSynchronizationCheck, ResolutionDegradationCheck,
    RetrospectiveImageUndersamplingCheck,
};
use super::project::checks_b::{
    CoilCombineTransformCheck, CoilSubsetCheck, CoilWhiteningCheck,
    HomomorphicBiasFieldCorrectionCheck, HomomorphicBiasFieldDecompositionCheck,
    SVDCoilCompressionOnInputCheck, ScoutAcquisitionTransformCheck, SliceProfileTransformCheck,
};
use super::project::checks_c::{ComplementaryRepMaskingCheck, MetaTaskUndersampleCheck};
use super::project::coils_spec::{CoilDropoutStage, CoilSubsetStage};
use super::project::combine::CoilCombine;
use super::project::compress::SvdCompression;
use super::project::digital_twin::DigitalTwin;
use super::project::espirit_stage::EspiritSensitivity;
use super::project::foreground::ForegroundMask;
use super::project::graph_encoding::GraphEncoding;
use super::project::hardware_unwarp::HardwareUnwarp as Unwarp;
use super::project::homomorphic::{Correction, Decomposition};
use super::project::intensity_aug::{Brightness, Contrast, RicianNoise};
use super::project::joint_rotation::JointRotation;
use super::project::kept::KeptMeasurementCheck;
use super::project::kspace_norm::KSpaceNormalization;
use super::project::layout::{
    ComplexToReal, CoordinateGrid, MinimumSpatialSize, SelectMiddleSlice, SlabToChannel,
};
use super::project::lesion::SyntheticLesion;
use super::project::marker::SyntheticMarker;
use super::project::meta_task::MetaTaskUndersample;
use super::project::motion_blur::MotionBlur;
use super::project::mrf_spiral::MrfSpiral;
use super::project::multi_echo::BundleMultiEcho as MultiEcho;
use super::project::noise_gate::NoiseGate;
use super::project::normalize::ImageNormalization;
use super::project::operator_consistent::OperatorConsistent;
use super::project::phase_residual::PhaseResidual;
use super::project::qmap_ulf::QmapUlf;
use super::project::rep_masking::ComplementaryRepMasking as ComplementaryRepMaskingStage;
use super::project::resample_ref::ResampleToReference;
use super::project::resolution::ResolutionDegradation as ResolutionStage;
use super::project::scout::ScoutAcquisition;
use super::project::sim2rank::Sim2Rank;
use super::project::slice_profile::SliceProfile;
use super::project::smart_geometric::SmartGeometric;
use super::project::sync::PhysicsSynchronization as PhysicsSync;
use super::project::temporal::{FrameDropout, PhaseShift, TemporalFlip};
use super::project::truncation::KSpaceTruncation as Truncation;
use super::project::undersample::ImageUndersampling;
use super::project::whiten::CoilWhitening;
use super::stage::artifacts::{Ghosting, RandomGhosting, RandomSpike, Spike};
use super::stage::crop_pad::{Crop, CropOrPad, Pad};
use super::stage::filters::{Blur, RandomBlur, RescaleIntensity};
use super::stage::flip::{Flip, RandomFlip};
use super::stage::gamma_bias::{BiasField, Gamma, RandomBiasField, RandomGamma};
use super::stage::intensity::{Noise, RandomNoise, ZNormalization};
use super::stage::resample::{RandomAnisotropy, Resample, Resize};
use super::stage::warp::{Affine as AffineStage, Elastic, RandomAffine, RandomElastic};
use super::stage::{Stage, StageSpec};

/// Makes a stage from its options.
pub type Build = fn(&Args<'_>) -> Result<Box<dyn Stage>, Refusal>;

/// Where a build's options come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// The stage reads none.
    Nothing,
    /// The call's `overrides`.
    Overrides,
    /// The transform's `_plane_options()` map.
    Op,
    /// That map and the call's `overrides`, the per-call values the shell derived.
    OpAndOverrides,
    /// That map alone; any override the call gives is refused by name.
    OpOnly,
}

/// How a row's stage is made from its options.
pub struct Built {
    pub spec: &'static Spec,
    pub make: Build,
    pub from: Source,
}

impl Built {
    /// Refuses, by name, a call value this build does not read. A build from the shell alone
    /// (`Op`) reads none; the other sources pass call values to `Args`, which refuses unknown ones.
    pub fn refuse_call_values<'k>(
        &self,
        mut names: impl Iterator<Item = &'k str>,
    ) -> Result<(), Refusal> {
        match (self.from, names.next()) {
            (Source::Op, Some(k)) => Err(unknown_option(self.spec.name, k, &[])),
            _ => Ok(()),
        }
    }
}

/// The spec of a stage that reads no option.
pub static NO_OPTIONS: Spec = Spec {
    name: "",
    options: &[],
};

/// A row's constructor check: the options it lists and the rule over them.
pub struct Check {
    pub spec: &'static Spec,
    pub run: fn(&Args<'_>) -> Result<(), Refusal>,
}

/// One name the plane serves.
pub struct Row {
    pub name: &'static str,
    pub kind: StageKind,
    /// The options the name lists in `plane_table()`; None where no check names them.
    pub spec: Option<&'static Spec>,
    pub build: Option<Built>,
    /// The rule over the options a shell's constructor gives, run before the shell builds.
    pub check: Option<Check>,
}

/// `$name => $kind` rows, each with `names [..]` (options listed, none read by a typed build),
/// `built $Type` (listed; built from the call's overrides), `shell $Type` (built from the
/// transform's `_plane_options()`, not listed), `call $Type` (that map and the call's overrides),
/// `check_shell`/`check_call ($Check, $Type)` (the constructor check's options listed; built as
/// `shell`/`call`), `check_shell (C, B, sealed)` (a `check_shell` whose build refuses every
/// override), `listed ([..], $Type)` (the constructor's options listed, built as `call`),
/// `unit $Type` (reads no option, not listed) or nothing.
macro_rules! stages {
    (
        $( $name:tt => $kind:ident $( $form:ident $spec:tt )? ),* $(,)?
    ) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum StageKind { $( $kind ),* }

        impl StageKind {
            pub const ALL: &[StageKind] = &[ $( StageKind::$kind ),* ];
        }

        pub const STAGES: &[Row] = &[
            $( Row {
                name: $name,
                kind: StageKind::$kind,
                spec: stages!(@spec $name $( $form $spec )?),
                build: stages!(@build $( $form $spec )?),
                check: stages!(@check $( $form $spec )?),
            }, )*
        ];
    };
    (@spec $name:tt) => { None };
    (@spec $name:tt names [ $( $o:literal ),* ]) => {
        Some(&Spec { name: $name, options: &[ $( Opt::any($o) ),* ] })
    };
    (@spec $name:tt built $ty:ty) => { Some(&<$ty as StageSpec>::SPEC) };
    (@spec $name:tt shell $ty:ty) => { None };
    (@spec $name:tt check $ty:ty) => { Some(&<$ty as OptionCheck>::SPEC) };
    (@spec $name:tt check_shell ($c:ty, $b:ty, sealed)) => { Some(&<$c as OptionCheck>::SPEC) };
    (@spec $name:tt check_shell ($c:ty, $b:ty)) => { Some(&<$c as OptionCheck>::SPEC) };
    (@spec $name:tt check_call ($c:ty, $b:ty)) => { Some(&<$c as OptionCheck>::SPEC) };
    (@spec $name:tt listed ([ $( $o:literal ),* ], $b:ty)) => {
        Some(&Spec { name: $name, options: &[ $( Opt::any($o) ),* ] })
    };
    (@spec $name:tt unit $t:tt) => { None };
    (@build) => { None };
    (@build names $o:tt) => { None };
    (@build check $ty:ty) => { None };
    (@build check_shell ($c:ty, $b:ty, sealed)) => { stages!(@make OpOnly $b) };
    (@build check_shell ($c:ty, $b:ty)) => { stages!(@make Op $b) };
    (@build check_call ($c:ty, $b:ty)) => { stages!(@make OpAndOverrides $b) };
    (@build listed ($o:tt, $b:ty)) => { stages!(@make OpAndOverrides $b) };
    (@build call $ty:ty) => { stages!(@make OpAndOverrides $ty) };
    (@spec $name:tt call $ty:ty) => { None };
    (@check call $ty:ty) => { None };
    (@build built $ty:ty) => { stages!(@make Overrides $ty) };
    (@build shell $ty:ty) => { stages!(@make Op $ty) };
    (@build unit $t:tt) => {
        Some(Built {
            spec: &NO_OPTIONS,
            make: |_| Ok(Box::new($t) as Box<dyn Stage>),
            from: Source::Nothing,
        })
    };
    (@check) => { None };
    (@check check $ty:ty) => {
        Some(Check { spec: &<$ty as OptionCheck>::SPEC, run: <$ty as OptionCheck>::run })
    };
    (@check check_shell ($c:ty, $b:ty, sealed)) => {
        Some(Check { spec: &<$c as OptionCheck>::SPEC, run: <$c as OptionCheck>::run })
    };
    (@check check_shell ($c:ty, $b:ty)) => {
        Some(Check { spec: &<$c as OptionCheck>::SPEC, run: <$c as OptionCheck>::run })
    };
    (@check check_call ($c:ty, $b:ty)) => {
        Some(Check { spec: &<$c as OptionCheck>::SPEC, run: <$c as OptionCheck>::run })
    };
    (@check $f:ident $t:tt) => { None };
    (@make $from:ident $ty:ty) => {
        Some(Built {
            spec: &<$ty as StageSpec>::SPEC,
            make: |a| Ok(Box::new(<$ty as StageSpec>::build(a)?) as Box<dyn Stage>),
            from: Source::$from,
        })
    };
}

stages! {
    "ZNormalization" => ZNormalization call ZNormalization,
    "RescaleIntensity" => RescaleIntensity call RescaleIntensity,
    "Noise" => Noise shell Noise,
    "RandomNoise" => RandomNoise shell RandomNoise,
    "Gamma" => Gamma shell Gamma,
    "RandomGamma" => RandomGamma shell RandomGamma,
    "BiasField" => BiasField shell BiasField,
    "RandomBiasField" => RandomBiasField shell RandomBiasField,
    "Blur" => Blur shell Blur,
    "RandomBlur" => RandomBlur shell RandomBlur,
    "Ghosting" => Ghosting shell Ghosting,
    "RandomGhosting" => RandomGhosting call RandomGhosting,
    "Spike" => Spike shell Spike,
    "RandomSpike" => RandomSpike shell RandomSpike,
    "Flip" => Flip call Flip,
    "RandomFlip" => RandomFlip call RandomFlip,
    "Crop" => Crop shell Crop,
    "Pad" => Pad shell Pad,
    "CropOrPad" => CropOrPad call CropOrPad,
    "Resample" => Resample call Resample,
    "Resize" => Resize shell Resize,
    "RandomAnisotropy" => RandomAnisotropy shell RandomAnisotropy,
    "Affine" => Affine shell AffineStage,
    "RandomAffine" => RandomAffine shell RandomAffine,
    "ElasticDeformation" => ElasticDeformation shell Elastic,
    "RandomElasticDeformation" => RandomElasticDeformation shell RandomElastic,
    "StampAcquiredExtent" => StampAcquiredExtent unit StampAcquiredExtent,
    "RefuseSpatialAugmentationOfPaddedSlice" => RefuseSpatialAugmentationOfPaddedSlice unit RefuseSpatialAugmentationOfPaddedSlice,
    "_NoOpTransform" => NoOpTransform unit NoOp,
    "_SyncSubjectAttributes" => SyncSubjectAttributes unit SyncSubjectAttributes,
    "_KSpaceToInputTransform" => KSpaceToInputTransform unit KSpaceToInput,
    "EnsureSpatialConsistency" => EnsureSpatialConsistency shell SpatialConsistency,
    "CoilSubset" => CoilSubset check_call (CoilSubsetCheck, CoilSubsetStage),
    "CoilDropout" => CoilDropout check_call (CoilDropoutCheck, CoilDropoutStage),
    "CoilWhitening" => CoilWhitening check_shell (CoilWhiteningCheck, CoilWhitening),
    "CoilCombineTransform" => CoilCombineTransform check_shell (CoilCombineTransformCheck, CoilCombine),
    "ImageNormalizationTransform" => ImageNormalizationTransform shell ImageNormalization,
    "KSpaceNormalizationTransform" => KSpaceNormalizationTransform shell KSpaceNormalization,
    "NoiseGateTransform" => NoiseGateTransform check_shell (NoiseGateTransformCheck, NoiseGate),
    "RetrospectiveImageUndersampling" => RetrospectiveImageUndersampling check_call (RetrospectiveImageUndersamplingCheck, ImageUndersampling),
    "AcquiredMeasurement" => AcquiredMeasurement check_shell (AcquiredMeasurementCheck, Acquired),
    "ESPIRiTSensitivityTransform" => ESPIRiTSensitivityTransform listed (["acs_size", "kernel_size", "eigen_threshold", "keys", "strict", "cache_max_mb", "loader_chain"], EspiritSensitivity),
    "KeptMeasurementCheck" => KeptMeasurementCheck unit KeptMeasurementCheck,
    "KSpaceTruncation" => KSpaceTruncation shell Truncation,
    "PhysicsInformedMasking" => PhysicsInformedMasking,
    "PhysicsSynchronization" => PhysicsSynchronization check_shell (PhysicsSynchronizationCheck, PhysicsSync),
    "ScoutAcquisitionTransform" => ScoutAcquisitionTransform check_shell (ScoutAcquisitionTransformCheck, ScoutAcquisition),
    "SVDCoilCompressionOnInput" => SVDCoilCompressionOnInput check_shell (SVDCoilCompressionOnInputCheck, SvdCompression),
    "ComplementaryRepMasking" => ComplementaryRepMasking check_call (ComplementaryRepMaskingCheck, ComplementaryRepMaskingStage),
    "ForegroundMaskExtractor" => ForegroundMaskExtractor shell ForegroundMask,
    "PhaseShiftTransform" => PhaseShiftTransform call PhaseShift,
    "TemporalFlipTransform" => TemporalFlipTransform call TemporalFlip,
    "FrameDropoutTransform" => FrameDropoutTransform call FrameDropout,
    "SlabToChannel" => SlabToChannel shell SlabToChannel,
    "SelectMiddleSlice" => SelectMiddleSlice shell SelectMiddleSlice,
    "ComplexToRealTransform" => ComplexToRealTransform shell ComplexToReal,
    "_EnsureMinimumSpatialSize" => EnsureMinimumSpatialSize shell MinimumSpatialSize,
    "CoordinateGridTransform" => CoordinateGridTransform shell CoordinateGrid,
    "RandomBrightness" => RandomBrightness call Brightness,
    "RandomContrast" => RandomContrast call Contrast,
    "RandomRicianNoise" => RandomRicianNoise call RicianNoise,
    "SyntheticMarkerTransform" => SyntheticMarkerTransform listed (["num_markers", "sigma_px", "amplitude", "seed", "run_seed"], SyntheticMarker),
    "SyntheticLesionTransform" => SyntheticLesionTransform listed (["lesion_type", "n_lesions", "radius_voxels", "intensity_jitter", "keys", "require_tissue_params", "seed", "run_seed"], SyntheticLesion),
    "GraphEncodingTransform" => GraphEncodingTransform shell GraphEncoding,
    "JointKSpaceImageRotation" => JointKSpaceImageRotation call JointRotation,
    "OperatorConsistentAugmentation" => OperatorConsistentAugmentation call OperatorConsistent,
    "HardwareUnwarp" => HardwareUnwarp shell Unwarp,
    "SimulateULFFromQMaps" => SimulateULFFromQMaps listed (["b0_source", "b0_target", "rho_map", "t1_map", "t2_map", "output_image", "render_target", "target_image", "beta", "gamma_t2", "tr", "te", "enable_noise", "enable_emi", "enable_gnl", "enable_maxwell", "run_seed"], QmapUlf),
    "NonCartesianSimulationTransform" => NonCartesianSimulationTransform,
    "MRFSpiralTrajectorySimulation" => MRFSpiralTrajectorySimulation listed (["schedule", "n_timepoints", "seed", "frames_per_input", "n_interleaves", "dcf_iterations"], MrfSpiral),
    "BundleMultiEcho" => BundleMultiEcho built MultiEcho,
    "_ResampleToReferenceTransform" => ResampleToReferenceTransform built ResampleToReference,
    "RandomB0Distortion" => RandomB0Distortion call B0Distortion,
    "RandomMotionBlur" => RandomMotionBlur call MotionBlur,
    "HomomorphicBiasFieldDecomposition" => HomomorphicBiasFieldDecomposition check_shell (HomomorphicBiasFieldDecompositionCheck, Decomposition),
    "HomomorphicBiasFieldCorrection" => HomomorphicBiasFieldCorrection check_shell (HomomorphicBiasFieldCorrectionCheck, Correction),
    "PhaseResidualTransform" => PhaseResidualTransform check_shell (PhaseResidualTransformCheck, PhaseResidual),
    "SliceProfileTransform" => SliceProfileTransform check_shell (SliceProfileTransformCheck, SliceProfile),
    "ResolutionDegradation" => ResolutionDegradation check_call (ResolutionDegradationCheck, ResolutionStage),
    "SmartGeometricStandardization" => SmartGeometricStandardization shell SmartGeometric,
    "Sim2RankDegradationTransform" => Sim2RankDegradation listed (["axis", "theta", "phase_encode_axis", "source", "seeding", "axis_kwargs", "input_keys", "run_seed"], Sim2Rank),
    "DigitalTwinDegradation" => DigitalTwinDegradation call DigitalTwin,
    "MetaTaskUndersample" => MetaTaskUndersample check_shell (MetaTaskUndersampleCheck, MetaTaskUndersample, sealed),
}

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

/// The registry names experiment YAML gives a transform, each served by its class's row. They
/// list no options of their own in `plane_table()`.
pub const ALIASES: [(&str, &str); 9] = [
    ("svd_coil_compression", "SVDCoilCompressionOnInput"),
    ("complementary_rep_masking", "ComplementaryRepMasking"),
    ("foreground_mask", "ForegroundMaskExtractor"),
    ("synthetic_marker", "SyntheticMarkerTransform"),
    ("synthetic_lesion", "SyntheticLesionTransform"),
    ("graph_encoding", "GraphEncodingTransform"),
    ("hardware_unwarp", "HardwareUnwarp"),
    ("simulate_ulf_from_qmaps", "SimulateULFFromQMaps"),
    ("mrf_spiral_trajectory_sim", "MRFSpiralTrajectorySimulation"),
];

/// The row of `name`, an alias resolving to its class's row; None for a name no stage serves.
pub fn row(name: &str) -> Option<&'static Row> {
    let name = ALIASES
        .iter()
        .find(|(a, _)| *a == name)
        .map_or(name, |(_, class)| *class);
    STAGES.iter().find(|r| r.name == name)
}

/// The kind `name` names; None for a name no stage serves.
pub fn lookup(name: &str) -> Option<StageKind> {
    row(name).map(|r| r.kind)
}

/// The options `name`'s constructor check accepts; None for a kind with no declared check.
pub fn spec(name: &str) -> Option<&'static Spec> {
    row(name).and_then(|r| r.spec)
}

/// The kind of `name` when Rust checks its constructor's options.
pub fn checked(name: &str) -> Option<StageKind> {
    spec(name).and(lookup(name))
}

/// The first of `names` that an earlier one already named.
pub fn repeated<'a>(names: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    let mut seen = std::collections::BTreeSet::new();
    names.into_iter().find(|n| !seen.insert(*n))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn every_name() -> impl Iterator<Item = &'static str> {
        STAGES
            .iter()
            .map(|r| r.name)
            .chain(ALIASES.map(|(a, _)| a))
            .chain(TREES)
            .chain(PYTHON_STEPS)
    }

    #[test]
    fn names_are_unique_and_disjoint_from_trees_and_python_steps() {
        assert_eq!(repeated(every_name()), None);
        assert_eq!(checked("CoilDropout"), Some(StageKind::CoilDropout));
        assert!(
            row("coil_whitening").is_none(),
            "a deleted alias is no stage name"
        );
        assert_eq!(
            lookup("svd_coil_compression"),
            Some(StageKind::SVDCoilCompressionOnInput)
        );
        assert_eq!(lookup("Compose"), None);
    }

    #[test]
    fn a_planted_repeat_is_named() {
        let planted = every_name().chain(["Gamma"]);
        assert_eq!(repeated(planted), Some("Gamma"));
        assert_eq!(repeated(["a", "b", "a"]), Some("a"));
        assert_eq!(repeated(["a", "b"]), None);
    }

    #[test]
    fn a_spec_carries_the_name_of_its_row() {
        for r in STAGES.iter().filter_map(|r| r.spec.map(|s| (r.name, s))) {
            assert_eq!(r.0, r.1.name);
            assert_eq!(repeated(r.1.names()), None, "{} repeats an option", r.0);
        }
    }

    #[test]
    fn a_unit_row_lists_no_options_and_a_built_row_lists_its_spec() {
        let built: Vec<_> = STAGES.iter().filter(|r| r.build.is_some()).collect();
        assert!(built.iter().any(|r| r.spec.is_none()));
        assert!(built.iter().any(|r| r.spec.is_some()));
    }

    #[test]
    fn a_stage_that_reads_no_option_refuses_one_that_is_given() {
        let given = [(
            "probability".to_owned(),
            super::super::super::sample::subject::Meta::Float(0.5),
        )];
        let r = Args::new(&NO_OPTIONS, &given).expect_err("an option nothing reads");
        assert!(r.to_string().contains("probability"), "{r}");
    }

    /// The aliases whose class has no row with a build.
    fn unbuilt<'a>(aliases: &[(&'a str, &str)]) -> Vec<&'a str> {
        aliases
            .iter()
            .filter(|(_, class)| row(class).is_none_or(|r| r.build.is_none()))
            .map(|(alias, _)| *alias)
            .collect()
    }

    #[test]
    fn an_alias_resolves_to_its_class_row_and_its_build() {
        assert_eq!(unbuilt(&ALIASES), Vec::<&str>::new());
        for (alias, class) in ALIASES {
            assert!(
                std::ptr::eq(row(alias).unwrap(), row(class).unwrap()),
                "{alias}"
            );
        }
    }

    #[test]
    fn an_alias_to_a_missing_or_unbuilt_class_turns_the_check_red() {
        let planted = [
            ("to_nothing", "NoSuchClass"),
            ("to_unbuilt", "NonCartesianSimulationTransform"),
        ];
        assert_eq!(unbuilt(&planted), vec!["to_nothing", "to_unbuilt"]);
    }
}
