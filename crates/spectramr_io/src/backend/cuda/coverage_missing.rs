/// Why a listed op has no CUDA path yet: the ruling of 2026-12-11 queues every host op for a
/// port (lanes L9a-L9d onward); a row whose reason is more specific says so.
const PENDING: &str = "not ported yet; queued by the 2026-12-11 every-feature-on-CUDA ruling";

/// Host ops with no CUDA path yet, each with its reason (the ratchet; see `coverage_tests`).
const MISSING: &[(&str, &str)] = &[
    ("stage:ConcatRole", PENDING),
    ("stage:ContrastViews", PENDING),
    ("stage:Resample", PENDING),
    ("stage:Resize", PENDING),
    ("stage:RefuseSpatialAugmentationOfPaddedSlice", PENDING),
    ("stage:_KSpaceToInputTransform", PENDING),
    ("stage:CoilWhitening", PENDING),
    ("stage:CoilCombineTransform", PENDING),
    ("stage:DoubleAngleB1", PENDING),
    ("stage:KSpaceNormalizationTransform", PENDING),
    ("stage:NoiseGateTransform", PENDING),
    ("stage:RetrospectiveImageUndersampling", PENDING),
    ("stage:ESPIRiTSensitivityTransform", PENDING),
    ("stage:KeptMeasurementCheck", PENDING),
    ("stage:KSpaceTruncation", PENDING),
    ("stage:PhysicsInformedMasking", PENDING),
    ("stage:PhysicsSynchronization", PENDING),
    ("stage:ScoutAcquisitionTransform", PENDING),
    ("stage:SVDCoilCompressionOnInput", PENDING),
    ("stage:ForegroundMaskExtractor", PENDING),
    ("stage:SyntheticMarkerTransform", PENDING),
    ("stage:GraphEncodingTransform", PENDING),
    ("stage:JointKSpaceImageRotation", PENDING),
    ("stage:OperatorConsistentAugmentation", PENDING),
    ("stage:HardwareUnwarp", PENDING),
    ("stage:SimulateULFFromQMaps", PENDING),
    ("stage:NonCartesianSimulationTransform", PENDING),
    ("stage:MRFSpiralTrajectorySimulation", PENDING),
    ("stage:BundleMultiEcho", PENDING),
    ("stage:_ResampleToReferenceTransform", PENDING),
    ("stage:RandomB0Distortion", PENDING),
    ("stage:HomomorphicBiasFieldDecomposition", PENDING),
    ("stage:HomomorphicBiasFieldCorrection", PENDING),
    ("stage:PhaseResidualTransform", PENDING),
    ("stage:SliceProfileTransform", PENDING),
    ("stage:ResolutionDegradation", PENDING),
    ("stage:SmartGeometricStandardization", PENDING),
    ("stage:Sim2RankDegradationTransform", PENDING),
    ("stage:DigitalTwinDegradation", PENDING),
    ("stage:MetaTaskUndersample", PENDING),
    ("stage:RepetitionAverage", PENDING),
    ("stage:RepetitionRegister", PENDING),
    ("stage:RepetitionTarget", PENDING),
    ("stage:FederatedPair", PENDING),
    ("stage:RepetitionLayout", PENDING),
    ("stage:AcquiredNoisePower", PENDING),
    ("stage:NufftAdjointRecon", PENDING),
    ("stage:B0FromEcho", PENDING),
    ("degrade:core_library/gaussian_blur", PENDING),
    ("degrade:core_library/bias_field", PENDING),
    ("degrade:core_library/gamma", PENDING),
    ("degrade:core_library/contrast", PENDING),
];

/// The most rows [`MISSING`] may hold; lower it as ports land, never raise it to hide one.
const CEILING: usize = 52;

/// Modes of a stage whose CUDA path exists or is planned but which that path cannot run yet:
/// `stage:<kind>[<mode>]`, with the reason. The same ratchet: rows only leave.
const MISSING_MODES: &[(&str, &str)] = &[
    (
        "stage:Affine[otsu]",
        "the Otsu border default needs a device Otsu threshold (the plain border mean runs)",
    ),
    (
        "stage:ZNormalization[masking_method]",
        "masked statistics need a device masked reduction",
    ),
    (
        "stage:RescaleIntensity[masking_method]",
        "masked percentiles need a device masked quantile",
    ),
    (
        "stage:CoilSubset[complex128_maps]",
        "unit-RSS maps of complex128 need a correctly rounded device float64 |z|",
    ),
];

/// The most rows [`MISSING_MODES`] may hold.
const MODES_CEILING: usize = 4;
