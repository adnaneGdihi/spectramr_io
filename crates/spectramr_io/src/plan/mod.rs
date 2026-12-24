//! The plane's declaration listing (`table`), the check of a serialised `PlaneSpec` against it
//! (`spec`), the read plan of a built index (`read_plan`) and a source's head stages (`heads`).
//! Pure Rust: the binding in `py/plane_spec.rs` raises a refusal as `PlaneRefused`.

pub mod canonical_json;
mod canonical_number;
pub mod heads;
pub mod heads_deferred;
pub mod read_plan;
pub mod rules;
pub mod spec;
pub mod table;

#[cfg(test)]
mod canonical_json_tests;
#[cfg(test)]
mod heads_bart_radial_tests;
#[cfg(test)]
mod heads_coil_tests;
#[cfg(test)]
mod heads_cross_tests;
#[cfg(test)]
mod heads_deferred_tests;
#[cfg(test)]
mod heads_drawn_tests;
#[cfg(test)]
mod heads_ismrmrd_tests;
#[cfg(test)]
mod heads_member_tests;
#[cfg(test)]
mod heads_order_tests;
#[cfg(test)]
mod heads_rep_triplet_tests;
#[cfg(test)]
mod heads_repetitions_tests;
#[cfg(test)]
mod heads_tests;
#[cfg(test)]
mod heads_triplet_tests;
#[cfg(test)]
mod read_plan_tests;
#[cfg(test)]
mod tests;

/// Why the plane cannot serve a plan: `area:kind[.option]` and the reason, as `PlaneRefused`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub area: String,
    pub kind: String,
    pub option: Option<String>,
    pub reason: String,
}

impl Refusal {
    pub fn new(area: &str, kind: &str, option: Option<&str>, reason: impl Into<String>) -> Self {
        Refusal {
            area: area.to_owned(),
            kind: kind.to_owned(),
            option: option.map(str::to_owned),
            reason: reason.into(),
        }
    }
}
