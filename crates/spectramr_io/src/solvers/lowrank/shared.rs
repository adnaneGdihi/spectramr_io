//! What the lane's methods share: the weight's declaration, the frame refusal and a length check.

use super::MAX_FRAMES;
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::meta::{Dim, OutputSpec, Workflow};
use crate::solvers::params::{Default, Must, ParamSpec, SCALE};

pub fn same(what: &str, got: usize, want: usize) -> Result<()> {
    if got != want {
        return Err(Error::Value(format!(
            "{what}: {got} elements against {want}"
        )));
    }
    Ok(())
}

/// The regimes with a time, echo, encoding or contrast series to couple.
pub const MULTI_FRAME: &[Workflow] = &[
    Workflow::Quantitative,
    Workflow::Fingerprinting,
    Workflow::Functional,
    Workflow::DiffusionWeighted,
    Workflow::Perfusion,
    Workflow::Flow,
    Workflow::Dynamic,
];
pub const FRAME: &[&str] = &["frame"];

/// The window of a 1-D signal's Hankel matrix.
pub const WINDOW: ParamSpec = ParamSpec {
    name: "window",
    ty: Ty::Maybe(&Ty::Int),
    default: Default::None,
    must: Must::AtLeast(2.0),
    doc: "Columns of the Hankel matrix; None takes half the signal.",
};

pub const SIGNAL: OutputSpec = OutputSpec {
    name: "signal",
    real: false,
    unit: "as_input",
    dims: &[Dim::Coils, Dim::Plane],
};

pub const LAM: &[ParamSpec] = &[
    ParamSpec {
        name: "lam",
        ty: Ty::Number,
        default: Default::Required,
        must: Must::AtLeast(0.0),
        doc: "The weight of the penalty, relative to the item's max |A^H y|. The best value \
              depends on the data; try 0.001 to 0.05.",
    },
    SCALE,
];

/// The nuclear norm of the whole series has its own scale.
pub const NUCLEAR_LAM: &[ParamSpec] = &[
    ParamSpec {
        name: "lam",
        ty: Ty::Number,
        default: Default::Required,
        must: Must::AtLeast(0.0),
        doc: "The weight of ||C(x)||_*, relative to the item's max |A^H y|. On three M4Raw \
              repetitions 0.05 changes the image by 6 %, 1 by 40 % and 5 leaves rank 1; try 0.1 \
              to 1.",
    },
    SCALE,
];

/// A coupled method needs at least two frames and at most [`MAX_FRAMES`].
pub fn frames(method: &str, s: &Shape) -> Result<()> {
    let f = s.coils.grid.frames;
    if !(2..=MAX_FRAMES).contains(&f) {
        return Err(Error::Value(format!(
            "{method}: couples 2 to {MAX_FRAMES} frames (the last leading dim of kspace), got {f}"
        )));
    }
    Ok(())
}
