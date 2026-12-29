//! Several diseases in one patient: what may be combined, the order they are painted in and the
//! draws each takes. A cell holds one lesion state, so where two overlap the one painted later
//! wins: the whole-organ change first, then the order of the pathology table (an assumption).

use super::draw::{Block, Draws};
use super::rows::{Anatomy, Pathology, pathologies};
use super::{Spec, late, refuse, rows};
use crate::core::error::Result;

/// A further disease of a [`Spec`], with the options of its own pathology.
#[derive(Clone, Debug, Default)]
pub struct Disease {
    pub pathology: String,
    pub stage: Option<String>,
    pub severity: Option<f64>,
    pub hours: Option<f64>,
    pub territory: Option<String>,
    pub contrast_agent: bool,
}

/// One disease of a patient: the spec its pathology reads and the draws it takes.
pub(super) struct Part {
    pub spec: Spec,
    pub row: &'static Pathology,
    /// Given as `pathology`, not in `also`.
    primary: bool,
    index: usize,
}

impl Part {
    fn new(spec: Spec, row: &'static Pathology, primary: bool) -> Self {
        let index = pathologies().position(|p| p.name == row.name && p.anatomy == row.anatomy);
        Part {
            spec,
            row,
            primary,
            index: index.expect("a row of the table"),
        }
    }

    /// The first disease draws as a patient with it alone does; another draws from a block of
    /// its own, so it does not depend on which others the patient has.
    pub fn draws(&self) -> Draws {
        match self.primary {
            true => Draws::new(self.spec.seed, Block::Pathology),
            false => Draws::further(self.spec.seed, self.index),
        }
    }
}

/// Refuse two diseases whose lesions could not be told apart: they share the labels of oedema or blood.
fn apart(parts: &[Part]) -> Result<()> {
    let of = |names: &[&str]| parts.iter().filter(|p| names.contains(&p.row.name)).count();
    if of(&late::MASSES) > 0 && of(&late::MASSES) + of(&["tumour", "haemorrhage"]) > 1 {
        return refuse(format!(
            "a patient has one of tumour, haemorrhage, {}",
            late::MASSES.join(", ")
        ));
    }
    Ok(())
}

/// The diseases of `spec` in the order they are painted.
pub(super) fn parts(spec: &Spec) -> Result<(&'static Anatomy, Vec<Part>)> {
    let (anatomy, first) = rows(spec)?;
    let mut parts = vec![Part::new(spec.clone(), first, true)];
    for d in &spec.also {
        let own = Spec {
            pathology: d.pathology.clone(),
            stage: d.stage.clone(),
            severity: d.severity,
            hours: d.hours,
            territory: d.territory.clone(),
            contrast_agent: d.contrast_agent,
            also: Vec::new(),
            ..spec.clone()
        };
        let row = rows(&own)?.1;
        if row.name == "healthy" || first.name == "healthy" {
            return refuse("a healthy patient takes no other disease".into());
        }
        if parts.iter().any(|p| p.row.name == row.name) {
            return refuse(format!("pathology '{}' is given twice", row.name));
        }
        parts.push(Part::new(own, row, false));
    }
    apart(&parts)?;
    parts.sort_by_key(|p| (!p.row.whole_organ, p.index));
    Ok((anatomy, parts))
}
