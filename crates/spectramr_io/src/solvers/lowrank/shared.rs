//! What the lane's methods share: the weight's declaration, the frame refusal and a length check.

use super::MAX_FRAMES;
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::meta::Workflow;
use crate::solvers::methods::{Record, Stat};
use crate::solvers::params::{Default, Must, ParamSpec, SCALE};
use crate::solvers::space::{Op, Space, neg, num, per};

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

/// The status of an item whose `A^H y` is zero.
pub const NO_SIGNAL: f64 = 4.0;

/// Gives an item with `size <= 0` the status [`NO_SIGNAL`]: its zero result is not a success.
pub fn no_signal<S: Space>(s: &S, size: &S::Scalars, rec: &Record<S>) -> Result<()> {
    let (seen, status) = (s.scalars(0.0)?, rec.at(Stat::Status));
    s.map(Op::Gt, per(size), num(0.0), &seen)?;
    s.map(Op::Mul, per(status), per(&seen), status)?;
    s.map(Op::Add, num(1.0), neg(&seen), &seen)?;
    s.map(Op::Mul, num(NO_SIGNAL), per(&seen), &seen)?;
    s.map(Op::Add, per(status), per(&seen), status)
}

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
