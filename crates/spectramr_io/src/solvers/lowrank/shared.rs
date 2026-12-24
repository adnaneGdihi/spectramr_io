//! What the lane's methods share: the weight's declaration, the frame refusal and a length check.

use super::MAX_FRAMES;
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::meta::{Dim, OutputSpec, Workflow};
use crate::solvers::methods::{Record, Stat};
use crate::solvers::params::{Default, Must, ParamSpec, SCALE};
use crate::solvers::space::{Op, Space, num, per};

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

/// The record of a method that runs all its iterations and never claims `converged`:
/// [`Stat::Residual`] comes in as the norm of the last change and `size` is that of the result.
/// Returns 0 per item, NaN where either norm is not finite.
pub fn unconverged<S: Space>(
    s: &S,
    rec: &Record<S>,
    iterations: usize,
    size: &S::Scalars,
) -> Result<S::Scalars> {
    rec.put(s, Stat::Iterations, num(iterations as f64))?;
    let (r, mark) = (rec.at(Stat::Residual), s.scalars(0.0)?);
    // A quotient of non-finite norms reads 0, so the norms are judged first.
    s.map(Op::Add, per(r), per(size), &mark)?;
    s.map(Op::Within, per(&mark), num(-1.0), rec.at(Stat::Status))?;
    s.map(Op::Div, per(r), per(size), r)?;
    s.map(Op::Sub, per(&mark), per(&mark), &mark)?;
    s.map(Op::Add, per(r), per(&mark), r)?;
    Ok(mark)
}

pub fn norm<S: Space>(s: &S, x: &S::Vector, out: &S::Scalars) -> Result<()> {
    s.dot(x, x, out)?;
    s.map(Op::Sqrt, per(out), num(0.0), out)
}
