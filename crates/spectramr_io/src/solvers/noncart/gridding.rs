//! `gridding`: `x = S^H N^H (w y) / sum w`, `w` the density compensation. Dividing by `sum w`
//! gives `N^H W N` a unit diagonal (the point spread function peaks at 1), so the image's scale
//! depends on how the trajectory covers k-space: that of the object only on the full grid.

use super::super::algo::Algorithm;
use super::super::check::Shape;
use super::super::meta::*;
use super::super::methods::{Inputs, Record};
use super::super::ops::Operator;
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::space::{Coils, Lead, Op, Space, num, per};
use super::sense_nufft::{Off, SenseNufft, sample_coils};
use super::{NUFFT, Ops, off_grid, refuse_trajectory};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;

pub(super) const DENSITY: &[ParamSpec] = &[
    ParamSpec {
        name: "density",
        ty: Ty::Text,
        default: Default::Text("pipe"),
        must: Must::OneOf(&["pipe", "given"]),
        doc: "pipe computes the Pipe-Menon weights of the trajectory, given takes weights=.",
    },
    ParamSpec {
        name: "dcf_iterations",
        ty: Ty::Int,
        default: Default::Int(10),
        must: Must::AtLeast(1.0),
        doc: "Pipe-Menon iterations; unread with density=given.",
    },
];

pub static META: SolverMeta = SolverMeta {
    name: "gridding",
    doc: "Density-compensated adjoint NUFFT, coils combined by their conjugate maps: \
          x = S^H N^H (w y) / sum w.",
    citation: "Pipe and Menon, Magn Reson Med 41:179 (1999)",
    family: Family::Direct,
    algorithm: Algorithm::ADJOINT,
    accel_limit: "none; undersampling shows as streaks or spiral swirl",
    map_sets: Axis::Independent,
    optional: &[Input::Weights],
    linear: true,
    convergence: Convergence::Direct,
    params: &[DENSITY],
    refuse: |s, p| {
        refuse_trajectory("gridding", s)?;
        refuse_density("gridding", s, p)
    },
    ..NUFFT
};

/// `weights=` and `density=` must agree.
pub(super) fn refuse_density(name: &str, s: &Shape, p: &Params) -> Result<()> {
    let given = s.inputs.contains(&Input::Weights);
    if given != (p.text("density")? == "given") {
        return Err(Error::Value(format!(
            "{name}: density={:?} and weights {} contradict each other",
            p.text("density")?,
            if given { "given" } else { "not given" }
        )));
    }
    Ok(())
}

/// Square-root weights and their lead dims.
pub(super) type Weighted<S> = (<S as Space>::Weights, Lead);

/// The square roots of the weights `density` asks for, and `sum w` per item.
pub(super) fn weights<S: Ops>(
    s: &S,
    c: &Coils,
    mask: (S::Weights, Lead),
    off: &Off<S>,
    p: &Params,
) -> Result<(Weighted<S>, S::Scalars)> {
    let (root, lead) = match p.text("density")? {
        "given" => mask,
        _ => {
            let spec = off.spec(c, (&mask.0, mask.1), false)?;
            (s.density(&spec, p.count("dcf_iterations")?)?, off.lead())
        }
    };
    // sum w is the squared norm of the weighted ones.
    let one = sample_coils(&Coils { coils: 1, ..*c }, off.m());
    let mut v = s.vector(one.data())?;
    s.fill(1.0, &mut v)?;
    s.weigh(&one, (&root, lead), &mut v)?;
    let sum = s.scalars(0.0)?;
    s.dot(&v, &v, &sum)?;
    s.map(Op::Div, num(1.0), per(&sum), &sum)?;
    Ok(((root, lead), sum))
}

/// `x = A^H (W y) / sum w`, `inverse` being `1 / sum w`.
pub(super) fn weighted_adjoint<S: Ops>(
    s: &S,
    a: &mut impl Operator<S>,
    y: &S::Vector,
    inverse: &S::Scalars,
    x: &mut S::Vector,
    rec: &Record<S>,
) -> Result<()> {
    a.rhs(s, y, x)?;
    s.scale(per(inverse), x)?;
    rec.done(s)
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let off = off_grid(META.name, &i.arrays)?;
    let (w, inverse) = weights(s, &i.coils, i.mask, &off, p)?;
    let mut a = SenseNufft::new(s, i.coils, i.maps, &off, w, false)?;
    weighted_adjoint(s, &mut a, i.y.kspace()?, &inverse, &mut out[0], rec)
}
