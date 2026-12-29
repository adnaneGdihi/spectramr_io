//! The tissue and lesion values of the patient twin, each with its status: read in the named
//! source, derived from it here, or an assumption with no source found. T1 and T2 in ms, ADC in
//! mm^2/s, PD relative to CSF, ppm the chemical shift. References are listed in
//! `docs/patient-twin.md`.

use super::body::{BODY, N_BODY};
use super::chest_disease::{CHEST_STATES, N_CHEST_STATE};
use super::late::{LATE, LATE_LABELS, N_LATE};
use super::organs::{N_ORGAN, ORGANS};
use super::parts::{N_PART, PARTS};
pub use super::states::*;
use super::structure::{N_STRUCTURE, STRUCTURE};
use super::torso::tissues::{N_NAME, N_TORSO, NAMES, TORSO};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Source,
    Derived,
    /// A measured value carried outside the measured fields.
    Extrapolated,
    Assumption,
}

impl Status {
    pub fn name(self) -> &'static str {
        match self {
            Status::Source => "source",
            Status::Derived => "derived",
            Status::Extrapolated => "extrapolated",
            Status::Assumption => "assumption",
        }
    }
}

/// A value with its status and reference (empty for an assumption).
#[derive(Clone, Copy, Debug)]
pub struct V(pub f64, pub Status, pub &'static str);

pub(super) const fn s(v: f64, r: &'static str) -> V {
    V(v, Status::Source, r)
}
pub(super) const fn d(v: f64, r: &'static str) -> V {
    V(v, Status::Derived, r)
}
pub(super) const fn a(v: f64) -> V {
    V(v, Status::Assumption, "")
}

/// The label names, indexed by the label value; one list for every anatomy. Those of `super::torso` follow the first,
/// then the lesions of the chest, then those of `super::late`.
pub const LABELS: [&str; N_EARLY_LABEL + LATE_LABELS.len()] = {
    let mut all = [""; N_EARLY_LABEL + LATE_LABELS.len()];
    let mut i = 0;
    while i < all.len() {
        all[i] = if i < N_FIRST_LABEL {
            FIRST_LABELS[i]
        } else if i < N_LABEL_BEFORE_CHEST {
            NAMES[i - N_FIRST_LABEL]
        } else if i < N_EARLY_LABEL {
            CHEST_STATES[i - N_LABEL_BEFORE_CHEST].name
        } else {
            LATE_LABELS[i - N_EARLY_LABEL]
        };
        i += 1;
    }
    all
};

pub(super) const N_FIRST_LABEL: usize = 69;
pub(super) const N_LABEL_BEFORE_CHEST: usize = N_FIRST_LABEL + N_NAME;
pub(super) const N_EARLY_LABEL: usize = N_LABEL_BEFORE_CHEST + N_CHEST_STATE;
const FIRST_LABELS: [&str; N_FIRST_LABEL] = [
    "background",
    "fat",
    "bone",
    "csf",
    "cortical_grey",
    "deep_grey",
    "white_matter",
    "ventricle",
    "cerebellum_brainstem",
    "ms_lesion",
    "stroke",
    "tumour_rim",
    "tumour_core",
    "oedema",
    "muscle",
    "marrow",
    "cartilage",
    "meniscus",
    "fluid",
    "cartilage_damage",
    "blood",
    "myocardium",
    "lung",
    "liver",
    "spleen",
    "renal_cortex",
    "renal_medulla",
    "gas",
    "bowel",
    "prostate_peripheral",
    "prostate_transition",
    "urine",
    "infarct",
    "infarct_oedema",
    "liver_lesion",
    "fatty_liver",
    "prostate_cancer",
    "ligament",
    "ligament_tear",
    "meniscus_tear",
    "fibroglandular",
    "vertebral_marrow",
    "nucleus_pulposus",
    "annulus_fibrosus",
    "spinal_cord",
    "thyroid",
    "tendon",
    "pancreas",
    "myometrium",
    "amniotic_fluid",
    "placenta",
    "fetal_white_matter",
    "fetal_grey_matter",
    "fetal_body",
    "breast_cancer",
    "disc_degenerated",
    "disc_herniation",
    "cuff_tear",
    "heart_valve",
    "fetal_lung",
    "fetal_liver",
    "fetal_kidney",
    "haemorrhage_hyperacute",
    "haemorrhage_acute",
    "haemorrhage_early_subacute",
    "haemorrhage_late_subacute",
    "haemorrhage_chronic",
    "haemosiderin",
    "white_matter_disease",
];

#[derive(Clone, Copy)]
pub struct Tissue {
    pub name: &'static str,
    pub label: u8,
    /// 3 T: T1, T2, PD, ADC (1e-3 mm^2/s), chemical shift (ppm).
    pub v: [V; 5],
    /// 1.5 T T1 and T2 where a source gives them.
    pub low: Option<[V; 2]>,
    /// ms of T2 per hour of acute stroke, 0 for tissue a stroke does not reach.
    pub acute_slope: V,
}

pub const BACKGROUND: u8 = 0;
pub const FAT: u8 = 1;
pub const BONE: u8 = 2;
pub const CSF: u8 = 3;
pub const CORTEX: u8 = 4;
pub const DEEP: u8 = 5;
pub const WHITE: u8 = 6;
pub const VENTRICLE: u8 = 7;
pub const CB_GREY: u8 = 8;
pub const CB_WHITE: u8 = 9;
pub const MUSCLE: u8 = 10;
pub const MARROW: u8 = 11;
pub const CARTILAGE: u8 = 12;
pub const MENISCUS: u8 = 13;
pub const FLUID: u8 = 14;
/// The tissues of the brain and the knee, whose draws come first.
pub const N_FIRST: usize = 15;
pub(super) const N_BEFORE_TORSO: usize = N_FIRST + N_BODY + N_STRUCTURE + N_ORGAN + N_PART;
pub(super) const N_BEFORE_LATE_TISSUE: usize = N_BEFORE_TORSO + N_TORSO;
pub const N_TISSUE: usize = N_BEFORE_LATE_TISSUE + N_LATE;

/// No signal: T1 and T2 are placeholders of 1 ms so no formula divides by zero.
const VOID: [V; 5] = [a(1.0), a(1.0), a(0.0), a(0.0), a(0.0)];
const CSF_V: [V; 5] = [
    s(4300.0, "Rooney 2007; Hopkins 1986"),
    s(2000.0, "Hopkins 1986, at 0.6 T and below"),
    s(1.0, "BrainWeb"),
    a(3.0),
    a(0.0),
];
const GREY_V: [V; 5] = [
    s(1331.0, "Wansapura 1999"),
    s(110.0, "Wansapura 1999"),
    s(0.86, "BrainWeb"),
    s(0.89, "Helenius 2002, at 1.5 T"),
    a(0.0),
];
const WHITE_V: [V; 5] = [
    s(832.0, "Wansapura 1999"),
    s(79.6, "Wansapura 1999"),
    s(0.77, "BrainWeb"),
    s(0.70, "Helenius 2002, at 1.5 T"),
    a(0.0),
];
const GREY_LOW: [V; 2] = [s(1197.0, "Wright 2008"), s(95.0, "Stanisz 2005, in vitro")];
const WHITE_LOW: [V; 2] = [s(646.0, "Wright 2008"), s(72.0, "Stanisz 2005, in vitro")];
const DRY: V = a(0.0);
const GREY_SLOPE: V = s(1.50, "Damion 2019");
const WHITE_SLOPE: V = s(1.40, "Damion 2019");

const fn t(
    name: &'static str,
    label: u8,
    v: [V; 5],
    low: Option<[V; 2]>,
    acute_slope: V,
) -> Tissue {
    Tissue {
        name,
        label,
        v,
        low,
        acute_slope,
    }
}

const fn knee(t1: V, t2: V, pd: V, adc: f64, ppm: f64) -> [V; 5] {
    [t1, t2, pd, a(adc), a(ppm)]
}

const PAZ: &str = "Pazahr 2023";

/// The rows of `super::body`, `super::structure` and `super::organs` follow, so an index never changes.
pub const TISSUES: [Tissue; N_TISSUE] = {
    let mut all = [FIRST[0]; N_TISSUE];
    let mut i = 0;
    while i < N_TISSUE {
        all[i] = if i < N_FIRST {
            FIRST[i]
        } else if i < N_FIRST + N_BODY {
            BODY[i - N_FIRST]
        } else if i < N_FIRST + N_BODY + N_STRUCTURE {
            STRUCTURE[i - N_FIRST - N_BODY]
        } else if i < N_FIRST + N_BODY + N_STRUCTURE + N_ORGAN {
            ORGANS[i - N_FIRST - N_BODY - N_STRUCTURE]
        } else if i >= N_BEFORE_LATE_TISSUE {
            LATE[i - N_BEFORE_LATE_TISSUE]
        } else if i >= N_BEFORE_TORSO {
            TORSO[i - N_BEFORE_TORSO]
        } else {
            PARTS[i - N_FIRST - N_BODY - N_STRUCTURE - N_ORGAN]
        };
        i += 1;
    }
    all
};

const FIRST: [Tissue; N_FIRST] = [
    t("background", 0, VOID, None, DRY),
    t(
        "fat",
        1,
        [
            s(404.0, PAZ),
            s(48.0, PAZ),
            s(1.0, "BrainWeb"),
            a(0.0),
            a(-3.4),
        ],
        None,
        DRY,
    ),
    t("cortical_bone", 2, VOID, None, DRY),
    t("csf", 3, CSF_V, None, DRY),
    t("cortical_grey", 4, GREY_V, Some(GREY_LOW), GREY_SLOPE),
    t("deep_grey", 5, GREY_V, Some(GREY_LOW), GREY_SLOPE),
    t("white_matter", 6, WHITE_V, Some(WHITE_LOW), WHITE_SLOPE),
    t("ventricle", 7, CSF_V, None, DRY),
    t("cerebellar_grey", 8, GREY_V, Some(GREY_LOW), GREY_SLOPE),
    t("cerebellar_white", 8, WHITE_V, Some(WHITE_LOW), WHITE_SLOPE),
    t(
        "muscle",
        14,
        knee(s(1256.0, PAZ), s(29.0, PAZ), s(1.0, "BrainWeb"), 1.5, 0.0),
        None,
        DRY,
    ),
    t(
        "marrow",
        15,
        knee(s(381.0, PAZ), s(52.0, PAZ), a(1.0), 0.5, -3.4),
        None,
        DRY,
    ),
    t(
        "cartilage",
        16,
        knee(s(1016.0, PAZ), s(39.0, PAZ), a(0.8), 1.3, 0.0),
        None,
        DRY,
    ),
    t(
        "meniscus",
        17,
        knee(
            d(803.0, "Mittal 2019"),
            d(21.8, "Mittal 2019"),
            a(0.7),
            1.1,
            0.0,
        ),
        None,
        DRY,
    ),
    t(
        "fluid",
        18,
        knee(s(2565.0, PAZ), s(653.0, PAZ), a(1.0), 2.8, 0.0),
        None,
        DRY,
    ),
];
