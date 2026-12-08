//! The plane's declaration listing (`table`), the check of a serialised `PlaneSpec` against it
//! (`spec`), and the read plan of a built index (`read_plan`). Pure Rust: the binding in
//! `py/plane_spec.rs` raises a refusal as `PlaneRefused`.

pub mod read_plan;
pub mod rules;
pub mod spec;
pub mod table;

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
