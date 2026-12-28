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

/// The name of each structure and the anatomy it belongs to.
const DETAILS: [(&str, &str); 10] = [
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
];

/// The structure that a disease lies in, drawn whether asked for or not.
const HOLDS: [(&str, &str); 2] = [("dementia", HIPPOCAMPUS), ("ligament_tear", LIGAMENTS)];

/// The block of a patient's draws that holds the shapes of the details.
pub const DRAWS: u64 = 1 << 24;

/// The structures that a slice within two of the reference one misses.
const FAR: [&str; 5] = [HIPPOCAMPUS, ATRIA, VALVES, CORONARIES, FETAL_ORGANS];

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
        let Some((_, of)) = DETAILS.iter().find(|(d, _)| d == name) else {
            let known: Vec<&str> = DETAILS.iter().map(|d| d.0).collect();
            return refuse(format!("unknown detail '{name}'; known {known:?}"));
        };
        if *of != anatomy {
            return refuse(format!(
                "detail '{name}' belongs to anatomy '{of}', not '{anatomy}'"
            ));
        }
    }
    let implied = |detail: &str| {
        let held = |p: &Part| HOLDS.contains(&(p.row.name, detail));
        parts.iter().any(held)
    };
    let chosen = DETAILS
        .iter()
        .map(|d| d.0)
        .filter(|d| spec.details.iter().any(|s| s == d) || implied(d));
    Ok(chosen.map(str::to_owned).collect())
}

pub(super) fn has(spec: &Spec, detail: &str) -> bool {
    spec.details.iter().any(|d| d == detail)
}
