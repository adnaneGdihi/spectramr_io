//! The table of `stages!` (declared in `stage_kinds.rs`): one row per name the plane serves,
//! with the form that says where its options come from and the type that builds it.

use super::super::super::sample::args::{Opt, Spec};
use super::super::project::acquired::AcquiredMeasurement as Acquired;
use super::super::project::b0_distortion::B0Distortion;
use super::super::project::b0_from_echo::B0FromEcho;
use super::super::project::bookkeeping::EnsureSpatialConsistency as SpatialConsistency;
use super::super::project::bookkeeping::{
    KSpaceToInput, NoOp, RefuseSpatialAugmentationOfPaddedSlice, StampAcquiredExtent,
    SyncSubjectAttributes,
};
use super::super::project::checks::{
    AcquiredMeasurementCheck, CoilDropoutCheck, NoiseGateTransformCheck, OptionCheck,
    PhaseResidualTransformCheck, PhysicsSynchronizationCheck, ResolutionDegradationCheck,
    RetrospectiveImageUndersamplingCheck,
};
use super::super::project::checks_b::{
    CoilCombineTransformCheck, CoilSubsetCheck, CoilWhiteningCheck,
    HomomorphicBiasFieldCorrectionCheck, HomomorphicBiasFieldDecompositionCheck,
    SVDCoilCompressionOnInputCheck, ScoutAcquisitionTransformCheck, SliceProfileTransformCheck,
};
use super::super::project::checks_c::{ComplementaryRepMaskingCheck, MetaTaskUndersampleCheck};
use super::super::project::coils_spec::{CoilDropoutStage, CoilSubsetStage};
use super::super::project::combine_spec::CoilStage;
use super::super::project::compress::SvdCompression;
use super::super::project::degrade::Degrade;
use super::super::project::degrade_build::DegradeCheck;
use super::super::project::digital_twin::DigitalTwin;
use super::super::project::double_angle_b1::DoubleAngleB1;
use super::super::project::espirit_stage::EspiritSensitivity;
use super::super::project::federated_pair::FederatedPair;
use super::super::project::foreground::ForegroundMask;
use super::super::project::graph_encoding::GraphEncoding;
use super::super::project::hardware_unwarp::HardwareUnwarp as Unwarp;
use super::super::project::homomorphic::{Correction, Decomposition};
use super::super::project::intensity_aug::{Brightness, Contrast, RicianNoise};
use super::super::project::joint_rotation::JointRotation;
use super::super::project::kept::KeptMeasurementCheck;
use super::super::project::kspace_norm::KSpaceNormalization;
use super::super::project::layout::{
    ComplexToReal, CoordinateGrid, MinimumSpatialSize, SelectMiddleSlice, SlabToChannel,
};
use super::super::project::lesion::SyntheticLesion;
use super::super::project::marker::SyntheticMarker;
use super::super::project::meta_task::MetaTaskUndersample;
use super::super::project::motion_blur::MotionBlur;
use super::super::project::mrf_spiral::MrfSpiral;
use super::super::project::multi_echo::BundleMultiEcho as MultiEcho;
use super::super::project::noise_gate::NoiseGate;
use super::super::project::noise_power::AcquiredNoisePower;
use super::super::project::non_cartesian::NonCartesian;
use super::super::project::normalize::ImageNormalization;
use super::super::project::nufft_recon::NufftRecon;
use super::super::project::operator_consistent::OperatorConsistent;
use super::super::project::phase_residual::PhaseResidual;
use super::super::project::physics_mask::PhysicsMasking;
use super::super::project::qmap_ulf::QmapUlf;
use super::super::project::rep_layout::RepetitionLayout;
use super::super::project::rep_masking::ComplementaryRepMasking as ComplementaryRepMaskingStage;
use super::super::project::rep_register::RepetitionRegister;
use super::super::project::rep_target::RepetitionTarget;
use super::super::project::repetition::RepetitionAverage;
use super::super::project::resample_ref::ResampleToReference;
use super::super::project::resolution::ResolutionDegradation as ResolutionStage;
use super::super::project::scout::ScoutAcquisition;
use super::super::project::sfc_keys::SfcKeys;
use super::super::project::sim2rank::Sim2Rank;
use super::super::project::slice_profile::SliceProfile;
use super::super::project::smart_geometric::SmartGeometric;
use super::super::project::sync::PhysicsSynchronization as PhysicsSync;
use super::super::project::temporal::{FrameDropout, PhaseShift, TemporalFlip};
use super::super::project::truncation::KSpaceTruncation as Truncation;
use super::super::project::undersample::ImageUndersampling;
use super::super::project::whiten::CoilWhitening;
use super::super::stage::artifacts::{Ghosting, RandomGhosting, RandomSpike, Spike};
use super::super::stage::centred_fit::CentredFit;
use super::super::stage::concat_role::ConcatRole;
use super::super::stage::contrast_views::ContrastViews;
use super::super::stage::crop_pad::{Crop, CropOrPad, Pad};
use super::super::stage::filters::{Blur, RandomBlur, RescaleIntensity};
use super::super::stage::flip::{Flip, RandomFlip};
use super::super::stage::gamma_bias::{BiasField, Gamma, RandomBiasField, RandomGamma};
use super::super::stage::intensity::{Noise, RandomNoise, ZNormalization};
use super::super::stage::resample::{RandomAnisotropy, Resample, Resize};
use super::super::stage::source_scale::{FixedScale, UnitRange};
use super::super::stage::warp::{Affine as AffineStage, Elastic, RandomAffine, RandomElastic};
use super::super::stage::{Stage, StageSpec};
use super::{Built, Check, NO_OPTIONS, Row, Source};

stages! {
    "ZNormalization" => call ZNormalization,
    "RescaleIntensity" => call RescaleIntensity,
    "Noise" => shell Noise,
    "RandomNoise" => shell RandomNoise,
    "Gamma" => shell Gamma,
    "RandomGamma" => shell RandomGamma,
    "BiasField" => shell BiasField,
    "RandomBiasField" => shell RandomBiasField,
    "Blur" => shell Blur,
    "RandomBlur" => shell RandomBlur,
    "Ghosting" => shell Ghosting,
    "RandomGhosting" => call RandomGhosting,
    "Spike" => shell Spike,
    "RandomSpike" => shell RandomSpike,
    "Flip" => call Flip,
    "RandomFlip" => call RandomFlip,
    "Crop" => shell Crop,
    "Pad" => shell Pad,
    "CropOrPad" => call CropOrPad,
    "CentredFit" => built CentredFit,
    "FixedScale" => built FixedScale,
    "UnitRange" => built UnitRange,
    "ConcatRole" => built ConcatRole,
    "ContrastViews" => built ContrastViews,
    "Resample" => call Resample,
    "Resize" => listed (["target_shape", "image_interpolation", "label_interpolation"], Resize),
    "RandomAnisotropy" => shell RandomAnisotropy,
    "Affine" => shell AffineStage,
    "RandomAffine" => shell RandomAffine,
    "ElasticDeformation" => shell Elastic,
    "RandomElasticDeformation" => shell RandomElastic,
    "StampAcquiredExtent" => unit StampAcquiredExtent,
    "RefuseSpatialAugmentationOfPaddedSlice" => unit RefuseSpatialAugmentationOfPaddedSlice,
    "_NoOpTransform" => unit NoOp,
    "_SyncSubjectAttributes" => unit SyncSubjectAttributes,
    "_KSpaceToInputTransform" => unit KSpaceToInput,
    "EnsureSpatialConsistency" => shell SpatialConsistency,
    "CoilSubset" => check_call (CoilSubsetCheck, CoilSubsetStage),
    "CoilDropout" => check_call (CoilDropoutCheck, CoilDropoutStage),
    "CoilWhitening" => check_shell (CoilWhiteningCheck, CoilWhitening),
    "CoilCombineTransform" => check_shell (CoilCombineTransformCheck, CoilStage),
    "DoubleAngleB1" => built DoubleAngleB1,
    "ImageNormalizationTransform" => shell ImageNormalization,
    "KSpaceNormalizationTransform" => shell KSpaceNormalization,
    "NoiseGateTransform" => check_shell (NoiseGateTransformCheck, NoiseGate),
    "RetrospectiveImageUndersampling" => check_call (RetrospectiveImageUndersamplingCheck, ImageUndersampling),
    "AcquiredMeasurement" => check_shell (AcquiredMeasurementCheck, Acquired),
    "ESPIRiTSensitivityTransform" => listed (["acs_size", "kernel_size", "eigen_threshold", "keys", "strict", "cache_max_mb", "loader_chain", "cache_dir"], EspiritSensitivity),
    "KeptMeasurementCheck" => unit KeptMeasurementCheck,
    "KSpaceTruncation" => shell Truncation,
    "PhysicsInformedMasking" => call PhysicsMasking,
    "PhysicsSynchronization" => check_shell (PhysicsSynchronizationCheck, PhysicsSync),
    "ScoutAcquisitionTransform" => check_shell (ScoutAcquisitionTransformCheck, ScoutAcquisition),
    "SVDCoilCompressionOnInput" => check_shell (SVDCoilCompressionOnInputCheck, SvdCompression),
    "ComplementaryRepMasking" => check_call (ComplementaryRepMaskingCheck, ComplementaryRepMaskingStage),
    "ForegroundMaskExtractor" => shell ForegroundMask,
    "PhaseShiftTransform" => call PhaseShift,
    "TemporalFlipTransform" => call TemporalFlip,
    "FrameDropoutTransform" => call FrameDropout,
    "SlabToChannel" => shell SlabToChannel,
    "SelectMiddleSlice" => shell SelectMiddleSlice,
    "ComplexToRealTransform" => shell ComplexToReal,
    "_EnsureMinimumSpatialSize" => shell MinimumSpatialSize,
    "CoordinateGridTransform" => shell CoordinateGrid,
    "RandomBrightness" => call Brightness,
    "RandomContrast" => call Contrast,
    "RandomRicianNoise" => call RicianNoise,
    "SyntheticMarkerTransform" => listed (["num_markers", "sigma_px", "amplitude", "seed", "run_seed"], SyntheticMarker),
    "SyntheticLesionTransform" => listed (["lesion_type", "n_lesions", "radius_voxels", "intensity_jitter", "keys", "require_tissue_params", "seed", "run_seed"], SyntheticLesion),
    "GraphEncodingTransform" => shell GraphEncoding,
    "JointKSpaceImageRotation" => call JointRotation,
    "OperatorConsistentAugmentation" => call OperatorConsistent,
    "HardwareUnwarp" => shell Unwarp,
    "SimulateULFFromQMaps" => listed (["b0_source", "b0_target", "rho_map", "t1_map", "t2_map", "output_image", "render_target", "target_image", "beta", "gamma_t2", "tr", "te", "enable_noise", "enable_emi", "enable_gnl", "enable_maxwell", "run_seed"], QmapUlf),
    "NonCartesianSimulationTransform" => call NonCartesian,
    "MRFSpiralTrajectorySimulation" => listed (["schedule", "n_timepoints", "seed", "frames_per_input", "n_interleaves", "dcf_iterations"], MrfSpiral),
    "BundleMultiEcho" => built MultiEcho,
    "_ResampleToReferenceTransform" => built ResampleToReference,
    "RandomB0Distortion" => call B0Distortion,
    "RandomMotionBlur" => call MotionBlur,
    "HomomorphicBiasFieldDecomposition" => check_shell (HomomorphicBiasFieldDecompositionCheck, Decomposition),
    "HomomorphicBiasFieldCorrection" => check_shell (HomomorphicBiasFieldCorrectionCheck, Correction),
    "PhaseResidualTransform" => check_shell (PhaseResidualTransformCheck, PhaseResidual),
    "SliceProfileTransform" => check_shell (SliceProfileTransformCheck, SliceProfile),
    "ResolutionDegradation" => check_call (ResolutionDegradationCheck, ResolutionStage),
    "SmartGeometricStandardization" => shell SmartGeometric,
    "Degrade" => check_shell (DegradeCheck, Degrade),
    "Sim2RankDegradationTransform" => listed (["axis", "theta", "phase_encode_axis", "source", "axis_kwargs", "input_keys", "run_seed"], Sim2Rank),
    "DigitalTwinDegradation" => call DigitalTwin,
    "MetaTaskUndersample" => check_shell (MetaTaskUndersampleCheck, MetaTaskUndersample, sealed),
    "RepetitionAverage" => built RepetitionAverage,
    "RepetitionRegister" => built RepetitionRegister,
    "RepetitionTarget" => built RepetitionTarget,
    "FederatedPair" => built FederatedPair,
    "RepetitionLayout" => built RepetitionLayout,
    "AcquiredNoisePower" => built AcquiredNoisePower,
    "NufftAdjointRecon" => built NufftRecon,
    "B0FromEcho" => built B0FromEcho,
    "SfcConformalFmriKeys" => built SfcKeys,
}
