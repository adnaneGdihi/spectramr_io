//! How much larger than drawn the head, the brain in it and its ventricles are, as the caller says
//! (`demographics.py`). Factors of lengths; 1 leaves every draw as it is.

use super::{Spec, refuse};
use crate::core::error::Result;

/// The least and the largest factor.
const RANGE: (f64, f64) = (0.5, 2.0);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sizes {
    /// Everything, along the three axes.
    pub head: f64,
    /// The pial surface inside a skull that stays.
    pub brain: f64,
    /// The width of the ventricles; their length grows with its root.
    pub ventricles: f64,
    /// The parts of the brain in plane, which an adult head of any size keeps as they are; a child's shrink with it.
    pub inner: f64,
}

pub(super) const DRAWN: Sizes = Sizes {
    head: 1.0,
    brain: 1.0,
    ventricles: 1.0,
    inner: 1.0,
};

/// The factors of `spec`, or a refusal.
pub(super) fn of(spec: &Spec) -> Result<Sizes> {
    let Some(sizes) = spec.sizes else {
        return Ok(DRAWN);
    };
    if spec.anatomy != "brain" {
        return refuse(format!(
            "sizes is a brain option; anatomy is '{}'",
            spec.anatomy
        ));
    }
    for (name, v) in [
        ("head", sizes.head),
        ("brain", sizes.brain),
        ("ventricles", sizes.ventricles),
        ("inner parts", sizes.inner),
    ] {
        if !(RANGE.0..=RANGE.1).contains(&v) {
            return refuse(format!(
                "the size of the {name} must be in {RANGE:?}, got {v}"
            ));
        }
    }
    if sizes.brain * 63.0 > 65.0 {
        return refuse(format!(
            "a brain of {} times its size does not fit its skull",
            sizes.brain
        ));
    }
    Ok(sizes)
}

/// The factor on the lengths of the prostate of `spec`, or a refusal.
pub(super) fn gland(spec: &Spec) -> Result<f64> {
    let k = spec.gland.unwrap_or(1.0);
    match (RANGE.0..=RANGE.1).contains(&k) {
        true => Ok(k),
        false => refuse(format!(
            "the size of the gland must be in {RANGE:?}, got {k}"
        )),
    }
}

/// Refuse a gland size for a patient without a prostate.
pub(super) fn check_gland(spec: &Spec, anatomy: &str) -> Result<()> {
    match spec.gland.is_some() && anatomy != "prostate" {
        true => refuse(format!(
            "gland is a prostate option; anatomy is '{anatomy}'"
        )),
        false => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(anatomy: &str, sizes: Option<Sizes>) -> Spec {
        Spec {
            anatomy: anatomy.into(),
            sizes,
            ..Spec::default()
        }
    }

    #[test]
    fn sizes_are_those_given_and_refused_outside_their_range() {
        let small = Sizes {
            brain: 0.9,
            ..DRAWN
        };
        assert_eq!(of(&spec("brain", None)).unwrap(), DRAWN);
        assert_eq!(of(&spec("brain", Some(small))).unwrap(), small);
        let refused =
            |anatomy: &str, sizes: Sizes| of(&spec(anatomy, Some(sizes))).unwrap_err().to_string();
        assert!(refused("heart", small).contains("a brain option"));
        let head = f64::NAN;
        assert!(refused("brain", Sizes { head, ..DRAWN }).contains("size of the head"));
        let ventricles = 2.5;
        assert!(
            refused(
                "brain",
                Sizes {
                    ventricles,
                    ..DRAWN
                }
            )
            .contains("ventricles")
        );
        assert!(
            refused(
                "brain",
                Sizes {
                    brain: 1.1,
                    ..DRAWN
                }
            )
            .contains("fit its skull")
        );
    }
}
