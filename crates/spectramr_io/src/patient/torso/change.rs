//! What the diseases of an abdomen or a pelvis change before its organs are drawn, and which of them no one patient
//! has together here.

use crate::core::error::Result;
use crate::patient::refuse;

/// Factors on the lengths of the organs; 1 leaves them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Change {
    pub right_liver: f64,
    pub left_liver: f64,
    pub spleen: f64,
    pub kidneys: f64,
    /// Of the inner zone of a prostate, which the rest of the gland follows.
    pub inner_gland: f64,
}

impl Default for Change {
    fn default() -> Self {
        Change {
            right_liver: 1.0,
            left_liver: 1.0,
            spleen: 1.0,
            kidneys: 1.0,
            inner_gland: 1.0,
        }
    }
}

type Grown = fn(&mut Change, f64);

/// The diseases that change the size of an organ, by their severity.
const GROWN: [(&str, Grown); 4] = [
    ("cirrhosis", |c, s| {
        c.right_liver *= 1.0 - 0.16 * s;
        c.left_liver *= 1.0 + 0.12 * s;
        c.spleen *= 1.0 + 0.45 * s;
    }),
    ("splenomegaly", |c, s| c.spleen *= 1.15 + 0.5 * s),
    ("polycystic_kidneys", |c, s| c.kidneys *= 1.12 + 0.5 * s),
    ("benign_hyperplasia", |c, s| c.inner_gland *= 1.2 + 0.7 * s),
];

/// The change by the `(name, severity)` of every disease.
pub fn of<'a>(diseases: impl Iterator<Item = (&'a str, f64)>) -> Change {
    let mut all = Change::default();
    for (name, severity) in diseases {
        for (_, grown) in GROWN.iter().filter(|g| g.0 == name) {
            grown(&mut all, severity);
        }
    }
    all
}

/// Whether a disease of this name changes the size of an organ.
pub fn changes(name: &str) -> bool {
    GROWN.iter().any(|g| g.0 == name)
}

/// Pairs that one patient cannot have here, and why.
const APART: [(&str, &str, &str); 4] = [
    (
        "renal_cyst",
        "polycystic_kidneys",
        "the cysts of both have one label",
    ),
    (
        "hydronephrosis",
        "polycystic_kidneys",
        "the cysts take the place of the renal pelvis",
    ),
    (
        "cirrhosis",
        "splenomegaly",
        "a cirrhosis enlarges the spleen already",
    ),
    (
        "cirrhosis",
        "fatty_liver",
        "both change the tissue of the whole liver, and a cell holds one state",
    ),
];

/// Refuse a pair of [`APART`].
pub fn check(names: &[&str]) -> Result<()> {
    for (one, other, why) in APART {
        if names.contains(&one) && names.contains(&other) {
            return refuse(format!("'{one}' and '{other}' do not go together: {why}"));
        }
    }
    Ok(())
}
