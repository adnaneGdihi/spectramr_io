//! The one name registry of the mask bindings, keyed by `(namespace, name)`. Same-named kinds that
//! differ by owner (`radial` the ordering and `radial` the NUFFT trajectory) are separate
//! entries, each with its own refusal text; a name outside its namespace is not found.

use super::super::core::names::named;
use super::family::{GEOMETRIES, Geometry};
use super::spec::{NUFFT, ORDERING, TrajKind};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Namespace {
    /// Accelerator families (`family.rs`).
    Family,
    /// Static line sets (`line_sets.rs`).
    Line,
    /// Cold-diffusion trajectory orderings.
    Ordering,
    /// NUFFT trajectories.
    Nufft,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineKind {
    Peripheral,
    Loader,
    Cartesian,
    Equispaced,
    Gaussian,
    Random,
    VariableDensity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Geometry(Geometry),
    Line(LineKind),
    Traj(TrajKind),
}

#[rustfmt::skip]
const LINES: [(&str, LineKind); 7] = [
    ("peripheral", LineKind::Peripheral),
    ("loader", LineKind::Loader),
    ("cartesian", LineKind::Cartesian),
    ("equispaced", LineKind::Equispaced),
    ("gaussian", LineKind::Gaussian),
    ("random", LineKind::Random),
    ("variable_density", LineKind::VariableDensity),
];

/// What `name` selects in `ns`, if anything.
pub fn lookup(ns: Namespace, name: &str) -> Option<Kind> {
    match ns {
        Namespace::Family => named(&GEOMETRIES, name).map(Kind::Geometry),
        Namespace::Line => named(&LINES, name).map(Kind::Line),
        Namespace::Ordering => named(&ORDERING, name).map(Kind::Traj),
        Namespace::Nufft => named(&NUFFT, name).map(Kind::Traj),
    }
}

/// The refusal of a name `ns` does not hold, in the owner's wording.
pub fn unknown(ns: Namespace, name: &str) -> String {
    match ns {
        Namespace::Family => format!("unknown mask family {name:?}"),
        Namespace::Line => format!("unknown line kind {name:?}"),
        Namespace::Ordering => format!("unknown trajectory {name:?}"),
        Namespace::Nufft => format!("Unknown trajectory type: {name}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_lives_in_its_namespace_only() {
        assert!(lookup(Namespace::Ordering, "radial").is_some());
        assert!(lookup(Namespace::Nufft, "radial").is_some());
        assert!(lookup(Namespace::Ordering, "epi").is_none());
        assert!(lookup(Namespace::Nufft, "golden_radial").is_none());
        assert!(lookup(Namespace::Family, "random").is_none());
        assert!(lookup(Namespace::Line, "random").is_some());
        assert_eq!(unknown(Namespace::Nufft, "x"), "Unknown trajectory type: x");
    }
}
