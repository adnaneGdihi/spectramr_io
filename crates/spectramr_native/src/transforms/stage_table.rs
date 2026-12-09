//! The table of `stages!` (declared in `stage_kinds.rs`): one row per name the plane serves,
//! with the form that says where its options come from and the type that builds it.

use super::super::super::sample::args::{Opt, Spec};
use super::super::project::acquired::AcquiredMeasurement as Acquired;
use super::super::project::b0_distortion::B0Distortion;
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
use super::super::project::combine::CoilCombine;
use super::super::project::compress::SvdCompression;
use super::super::project::digital_twin::DigitalTwin;
use super::super::project::espirit_stage::EspiritSensitivity;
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
use super::super::project::non_cartesian::NonCartesian;
use super::super::project::normalize::ImageNormalization;
use super::super::project::operator_consistent::OperatorConsistent;
use super::super::project::phase_residual::PhaseResidual;
use super::super::project::physics_mask::PhysicsMasking;
use super::super::project::qmap_ulf::QmapUlf;
use super::super::project::rep_masking::ComplementaryRepMasking as ComplementaryRepMaskingStage;
use super::super::project::resample_ref::ResampleToReference;
use super::super::project::resolution::ResolutionDegradation as ResolutionStage;
use super::super::project::scout::ScoutAcquisition;
use super::super::project::sim2rank::Sim2Rank;
use super::super::project::slice_profile::SliceProfile;
use super::super::project::smart_geometric::SmartGeometric;
use super::super::project::sync::PhysicsSynchronization as PhysicsSync;
use super::super::project::temporal::{FrameDropout, PhaseShift, TemporalFlip};
use super::super::project::truncation::KSpaceTruncation as Truncation;
use super::super::project::undersample::ImageUndersampling;
use super::super::project::whiten::CoilWhitening;
use super::super::stage::artifacts::{Ghosting, RandomGhosting, RandomSpike, Spike};
use super::super::stage::crop_pad::{Crop, CropOrPad, Pad};
use super::super::stage::filters::{Blur, RandomBlur, RescaleIntensity};
use super::super::stage::flip::{Flip, RandomFlip};
use super::super::stage::gamma_bias::{BiasField, Gamma, RandomBiasField, RandomGamma};
use super::super::stage::intensity::{Noise, RandomNoise, ZNormalization};
use super::super::stage::resample::{RandomAnisotropy, Resample, Resize};
use super::super::stage::warp::{Affine as AffineStage, Elastic, RandomAffine, RandomElastic};
use super::super::stage::{Stage, StageSpec};
use super::{Built, Check, NO_OPTIONS, Row, Source};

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
    "PhysicsInformedMasking" => PhysicsInformedMasking call PhysicsMasking,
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
    "NonCartesianSimulationTransform" => NonCartesianSimulationTransform call NonCartesian,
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
