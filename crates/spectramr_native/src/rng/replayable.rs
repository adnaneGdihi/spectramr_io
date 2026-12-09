//! The table of replayable draws the binding accepts (`replay::REPLAYABLE`).

use super::replay::Legal;

/// What the binding accepts: each op is a stage's draw op, each role a value its stage reads
/// through `DrawScope::replayed_as` (`transforms/project/tests_replay.rs` consumes every one).
pub const REPLAYABLE: Legal = &[
    ("CoilDropout", &["keep"]),
    ("ComplementaryRepMasking", &["draws"]),
    ("DigitalTwinDegradation", &["master_seed"]),
    ("FrameDropoutTransform", &["keep"]),
    ("JointKSpaceImageRotation", &["angle", "shift"]),
    ("NonCartesianSimulationTransform", &["noise"]),
    ("OperatorConsistentAugmentation", &["element", "noise"]),
    ("PhaseShiftTransform", &["shift"]),
    ("PhysicsInformedMasking", &["mask"]),
    ("RandomB0Distortion", &["field", "noise", "u"]),
    ("RandomBrightness", &["factors"]),
    ("RandomContrast", &["factors"]),
    ("RandomMotionBlur", &["direction"]),
    ("RandomRicianNoise", &["fields"]),
    ("ResolutionDegradation", &["indices"]),
    ("RetrospectiveImageUndersampling", &["mask"]),
    (
        "Sim2RankDegradationTransform",
        &["draws", "master_seed", "theta"],
    ),
    ("SimulateULFFromQMaps", &["draws"]),
    ("SyntheticLesionTransform", &["lesions"]),
    ("SyntheticMarkerTransform", &["centres"]),
    ("TemporalFlipTransform", &["u"]),
];
