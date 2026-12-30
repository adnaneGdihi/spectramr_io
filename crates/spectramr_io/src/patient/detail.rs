//! What a patient may have drawn beyond the plain anatomy: one row per structure, off unless the spec names
//! it or a disease lies in it. Without a row the scene is the plain one, bit for bit.

use super::diseases::Part;
use super::draw::{Rec, Record, put};
use super::{Spec, refuse};
use crate::core::error::Result;

pub const SINUSES: &str = "sinuses";
pub const GYRI: &str = "gyri";
pub const HIPPOCAMPUS: &str = "hippocampus";
pub const LIGAMENTS: &str = "ligaments";
pub const PATELLAR_CARTILAGE: &str = "patellar_cartilage";
pub const PANCREAS: &str = "pancreas";
pub const ATRIA: &str = "atria";
pub const VALVES: &str = "valves";
pub const CORONARIES: &str = "coronary_arteries";
pub const FETAL_ORGANS: &str = "fetal_organs";
pub const TRUE_SHAPE: &str = "true_shape";
/// A pelvis, an abdomen or a thorax as a part of one body: the ribs, the lungs and the diaphragm are those of the thorax,
/// what lies under it and the bowel in the pelvis are those of the abdomen. `connected_body` puts them together.
pub const JOINED: &str = "joined";

/// The name of each structure and an anatomy that has it.
const DETAILS: [(&str, &str); 19] = [
    (SINUSES, "brain"),
    (GYRI, "brain"),
    (HIPPOCAMPUS, "brain"),
    (LIGAMENTS, "knee"),
    (PATELLAR_CARTILAGE, "knee"),
    (PANCREAS, "abdomen"),
    (ATRIA, "heart"),
    (VALVES, "heart"),
    (CORONARIES, "heart"),
    (FETAL_ORGANS, "fetus"),
    (TRUE_SHAPE, "abdomen"),
    (TRUE_SHAPE, "prostate"),
    (TRUE_SHAPE, "brain"),
    (TRUE_SHAPE, "lumbar_spine"),
    (TRUE_SHAPE, "neck"),
    (JOINED, "prostate"),
    (JOINED, "female_pelvis"),
    (JOINED, "abdomen"),
    (JOINED, "thorax"),
];

/// The structure that a disease lies in, drawn whether asked for or not.
const HOLDS: [(&str, &str); 14] = [
    ("dementia", HIPPOCAMPUS),
    ("ligament_tear", LIGAMENTS),
    ("renal_cyst", TRUE_SHAPE),
    ("renal_cancer", TRUE_SHAPE),
    ("hydronephrosis", TRUE_SHAPE),
    ("polycystic_kidneys", TRUE_SHAPE),
    ("cirrhosis", TRUE_SHAPE),
    ("gallstones", TRUE_SHAPE),
    ("pancreatic_cancer", TRUE_SHAPE),
    ("liver_metastases", TRUE_SHAPE),
    ("haemangioma", TRUE_SHAPE),
    ("splenomegaly", TRUE_SHAPE),
    ("benign_hyperplasia", TRUE_SHAPE),
    ("epilepsy_sclerosis", HIPPOCAMPUS),
];

/// The block of a patient's draws that holds the shapes of the details.
pub const DRAWS: u64 = 1 << 24;

/// The structures that a slice within two of the reference one misses.
const FAR: [&str; 6] = [
    HIPPOCAMPUS,
    ATRIA,
    VALVES,
    CORONARIES,
    FETAL_ORGANS,
    TRUE_SHAPE,
];

/// Whether `spec` draws a structure outside the usual slices.
pub(super) fn far(spec: &Spec) -> bool {
    FAR.iter().any(|d| has(spec, d))
}

/// Every `(detail, anatomy)`.
pub fn list() -> Vec<(&'static str, &'static str)> {
    DETAILS.to_vec()
}

/// Names in `record` what `spec` draws beyond the plain anatomy.
pub(super) fn note(spec: &Spec, record: &mut Record) {
    if !spec.details.is_empty() {
        let names = spec.details.iter().map(|d| Rec::S(d.clone())).collect();
        put(record, "details", Rec::L(names));
    }
}

/// The structures of `spec`, those of its diseases included.
pub(super) fn all(spec: &Spec, anatomy: &str, parts: &[Part]) -> Result<Vec<String>> {
    for name in &spec.details {
        let own = DETAILS.iter().filter(|(d, _)| d == name);
        let of: Vec<&str> = own.map(|d| d.1).collect();
        if of.is_empty() {
            let mut known: Vec<&str> = DETAILS.iter().map(|d| d.0).collect();
            known.dedup();
            return refuse(format!("unknown detail '{name}'; known {known:?}"));
        }
        if !of.contains(&anatomy) {
            return refuse(format!(
                "detail '{name}' belongs to anatomy '{}', not '{anatomy}'",
                of.join("' or '")
            ));
        }
    }
    let implied = |detail: &str| {
        let held = |p: &Part| HOLDS.contains(&(p.row.name, detail));
        parts.iter().any(held)
    };
    let chosen = DETAILS
        .iter()
        .filter(|d| d.1 == anatomy)
        .map(|d| d.0)
        .filter(|d| spec.details.iter().any(|s| s == d) || implied(d));
    Ok(chosen.map(str::to_owned).collect())
}

/// Whether an abdomen or a prostate is drawn with organs as volumes, which a part of a body always is.
pub(super) fn solid(spec: &Spec) -> bool {
    has(spec, TRUE_SHAPE) || has(spec, JOINED)
}

pub(super) fn has(spec: &Spec, detail: &str) -> bool {
    spec.details.iter().any(|d| d == detail)
}
