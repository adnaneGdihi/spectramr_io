//! Every stage the plane builds from a transform object, declared once by `stages!` (the table
//! is `stage_table.rs`): the name a class gives in `_plane_stage`, the options it lists and the
//! build that makes it. A plan's declared options outside the spec are refused, and a project
//! shell's constructor check (`plane_project_check`) accepts no other name. Every row has a
//! build: the macro has no form without one, so such a row does not compile.
//! `plane_table()` lists the rows, so a name lives once. `TREES` and `PYTHON_STEPS` are the
//! classes the tree builder (`py/classes/stages.rs`) hosts without a stage: containers, and
//! steps whose work is Python by design.

use super::super::core::refusal::Refusal;
use super::super::sample::args::{Args, Spec, unknown_option};
use super::stage::Stage;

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
    /// The options the name lists in `plane_table()`; None where no check names them.
    pub spec: Option<&'static Spec>,
    pub build: Built,
    /// The rule over the options a shell's constructor gives, run before the shell builds.
    pub check: Option<Check>,
}

/// `$name => $form` rows, the form saying where the build's options come from and which it lists:
/// `built $Type` (listed; built from the call's overrides), `shell $Type` (built from the
/// transform's `_plane_options()`, not listed), `call $Type` (that map and the call's overrides),
/// `check_shell`/`check_call ($Check, $Type)` (the constructor check's options listed; built as
/// `shell`/`call`), `check_shell (C, B, sealed)` (a `check_shell` whose build refuses every
/// override), `listed ([..], $Type)` (the constructor's options listed, built as `call`) or
/// `unit $Type` (reads no option, not listed). There is no form without a build.
macro_rules! stages {
    ( $( $name:tt => $form:ident $spec:tt ),* $(,)? ) => {
        pub const STAGES: &[Row] = &[
            $( Row {
                name: $name,
                spec: stages!(@spec $name $form $spec),
                build: stages!(@build $form $spec),
                check: stages!(@check $form $spec),
            }, )*
        ];
    };
    (@spec $name:tt built $ty:ty) => { Some(&<$ty as StageSpec>::SPEC) };
    (@spec $name:tt shell $ty:ty) => { None };
    (@spec $name:tt call $ty:ty) => { None };
    (@spec $name:tt unit $t:tt) => { None };
    (@spec $name:tt check_shell ($c:ty, $b:ty, sealed)) => { Some(&<$c as OptionCheck>::SPEC) };
    (@spec $name:tt check_shell ($c:ty, $b:ty)) => { Some(&<$c as OptionCheck>::SPEC) };
    (@spec $name:tt check_call ($c:ty, $b:ty)) => { Some(&<$c as OptionCheck>::SPEC) };
    (@spec $name:tt listed ([ $( $o:literal ),* ], $b:ty)) => {
        Some(&Spec { name: $name, options: &[ $( Opt::any($o) ),* ] })
    };
    (@build built $ty:ty) => { stages!(@make Overrides $ty) };
    (@build shell $ty:ty) => { stages!(@make Op $ty) };
    (@build call $ty:ty) => { stages!(@make OpAndOverrides $ty) };
    (@build check_shell ($c:ty, $b:ty, sealed)) => { stages!(@make OpOnly $b) };
    (@build check_shell ($c:ty, $b:ty)) => { stages!(@make Op $b) };
    (@build check_call ($c:ty, $b:ty)) => { stages!(@make OpAndOverrides $b) };
    (@build listed ($o:tt, $b:ty)) => { stages!(@make OpAndOverrides $b) };
    (@build unit $t:tt) => {
        Built {
            spec: &NO_OPTIONS,
            make: |_| Ok(Box::new($t) as Box<dyn Stage>),
            from: Source::Nothing,
        }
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
        Built {
            spec: &<$ty as StageSpec>::SPEC,
            make: |a| Ok(Box::new(<$ty as StageSpec>::build(a)?) as Box<dyn Stage>),
            from: Source::$from,
        }
    };
}

#[path = "stage_table.rs"]
mod table;

pub use table::STAGES;

/// The containers whose members are stages of their own.
pub const TREES: [&str; 3] = ["Compose", "OneOf", "TracedCompose"];

/// The plane classes that run their owner's Python by design (a sidecar read, the logger, a
/// user callable, a torch step with a device form of its own), each with the options a config may
/// give it (none where the config gives none).
pub const PYTHON_STEPS: [(&str, &[&str]); 17] = [
    (
        "BrainExtraction",
        &[
            "image",
            "apply_to",
            "threshold",
            "smoothness",
            "iterations",
            "height_mm",
        ],
    ),
    ("CanonicalOrientation", &[]),
    (
        "Deface",
        &[
            "image",
            "apply_to",
            "mask",
            "margin_mm",
            "angle_deg",
            "fill",
        ],
    ),
    (
        "DiffusionMotionCorrection",
        &["image", "target", "kind", "reference", "interpolation"],
    ),
    ("GibbsUnringing", &["images", "axes", "shifts", "window"]),
    ("Lambda", &[]),
    ("LoadAcquisitionMetadata", &[]),
    ("LoadDWIMetadata", &[]),
    (
        "N4BiasFieldCorrection",
        &[
            "images",
            "field_from",
            "mask",
            "shrink",
            "mesh",
            "iterations",
            "tolerance",
            "fwhm",
            "noise",
            "bins",
        ],
    ),
    (
        "NormaliseToTemplate",
        &[
            "template",
            "image",
            "apply_to",
            "template_mask",
            "mask",
            "interpolation",
            "iterations",
            "smoothing_mm",
            "radius",
        ],
    ),
    (
        "RegisterToReference",
        &["reference", "moving", "kind", "metric", "interpolation"],
    ),
    (
        "SeriesMotionCorrection",
        &["image", "target", "reference", "metric", "interpolation"],
    ),
    (
        "SliceTimingCorrection",
        &[
            "times",
            "image",
            "target",
            "slice_axis",
            "tr_s",
            "reference_s",
        ],
    ),
    ("SpatialSmoothing", &["fwhm_mm", "images", "mask"]),
    (
        "SusceptibilityUnwarp",
        &["up", "down", "axis", "like_up", "like_down", "smooth"],
    ),
    (
        "TargetScanner",
        &[
            "protocol",
            "tissue_contrast",
            "slice_mm",
            "apodization",
            "noise_scale",
            "voxel_spacing_mm",
            "run_seed",
        ],
    ),
    ("_ValDebugStats", &[]),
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

/// The first of `names` that an earlier one already named.
pub fn repeated<'a>(names: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    let mut seen = std::collections::BTreeSet::new();
    names.into_iter().find(|n| !seen.insert(*n))
}

#[cfg(test)]
#[path = "stage_kinds_tests.rs"]
mod tests;
