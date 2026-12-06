//! The plane rules Rust decides, each built from the name table its parse site reads, so the
//! listing and the decision cannot drift. `PlaneSpec.rules` values are checked against these.

use super::super::coils::kspace::Pairing;
use super::super::degrade::Pool;
use super::super::sample::cast_output::CastNan;
use super::super::transforms::project::combine::RealInput;
use super::super::transforms::project::kspace_scale::PatchDims;
use super::super::transforms::project::normalize::{Magnitude, ZeroStd};
use super::super::transforms::project::undersample::MASK_SEED;

/// The value `table` names `s`; the one lookup every rule's parse site uses.
pub fn named<T: Copy>(table: &[(&str, T)], s: &str) -> Option<T> {
    table.iter().find(|(n, _)| *n == s).map(|(_, v)| *v)
}

fn names<T>(table: &[(&'static str, T)]) -> Vec<String> {
    table.iter().map(|(n, _)| (*n).to_owned()).collect()
}

/// How a rule's value is written in the spec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Text,
    Int,
}

pub struct Rule {
    pub id: &'static str,
    pub form: Form,
    /// The values Rust serves, as their canonical text (an int as its decimal token).
    pub choices: Vec<String>,
}

/// Every rule id Rust reads, sorted by id.
pub fn rules() -> Vec<Rule> {
    let text = |id, choices| Rule {
        id,
        form: Form::Text,
        choices,
    };
    vec![
        text("coil.real_input", names(&RealInput::NAMES)),
        text("dataset.rss_volume_pairing", names(&Pairing::NAMES)),
        text("degrade.pool", names(&Pool::NAMES)),
        text("kspace.magnitude", names(&Magnitude::NAMES)),
        text("kspace.zero_std", names(&ZeroStd::NAMES)),
        text("patch.dims", names(&PatchDims::NAMES)),
        Rule {
            id: "undersample.mask_seed",
            form: Form::Int,
            choices: vec![MASK_SEED.to_string()],
        },
        text("writer.cast_nan", names(&CastNan::NAMES)),
    ]
}
