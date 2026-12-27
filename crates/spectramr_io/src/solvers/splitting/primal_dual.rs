//! The primal-dual methods on Cartesian SENSE: their parameters and their run.

use super::super::methods::{Inputs, Record, Stat};
use super::super::params::{Default, Must, ParamSpec, Params, stop};
use super::super::space::per;
use super::Set;
use super::pdhg::{Constraint, Options, Pdhg};
use super::shared::{Problem, buffers, problem, report};
use super::terms::Term;
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::Backend;

pub const STOP: &[ParamSpec] = &stop(300, 1e-3, 1e-6);
pub const STEPS: &[ParamSpec] = &[
    ParamSpec {
        name: "sigma",
        ty: Ty::Number,
        default: Default::Number(0.1),
        must: Must::Above(0.0),
        doc: "The dual step; the primal one follows from it and the operator norm.",
    },
    ParamSpec {
        name: "constraint",
        ty: Ty::Text,
        default: Default::Text("none"),
        must: Must::OneOf(&["none", "real", "nonneg"]),
        doc: "Hold the image real, or real and not negative.",
    },
];

pub(in crate::solvers) fn constraint(p: &Params) -> Result<Constraint> {
    match p.text("constraint")? {
        "none" => Ok(Constraint::None),
        "real" => Ok(Constraint::Set(Set::Real)),
        "nonneg" => Ok(Constraint::Set(Set::NonNeg)),
        other => Err(Error::Value(format!("unknown constraint {other:?}"))),
    }
}

/// Solves with the terms `make(lam)` returns; `gradient` is Condat-Vu.
pub fn solve<S: Backend, T: Term<S>>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    x: &mut S::Vector,
    rec: &Record<S>,
    (gradient, make): (bool, impl FnOnce(&S, S::Scalars) -> Result<T>),
) -> Result<()> {
    let y = i.y;
    let Problem { mut a, b, lam, my } = problem(s, i, p, x, rec, !gradient)?;
    let mut term = make(s, lam)?;
    let terms: &mut [&mut dyn Term<S>] = &mut [&mut term];
    let o = Options {
        rule: p.rule(S::HOST)?,
        sigma: p.number("sigma")?,
        gradient,
        constraint: constraint(p)?,
    };
    let my = match my {
        Some(v) => v,
        None => s.vector(0)?,
    };
    let lip = rec.at(Stat::Lipschitz);
    let mut f = Pdhg::start(s, o, &mut a, terms, lip, &b, my, x)?;
    let mut kx = buffers(s, terms)?;
    let value = s.scalars(0.0)?;
    f.advance(s, o.rule.max_iter, &mut a, terms)?;
    s.copy(&f.x, x)?;
    rec.put(s, Stat::Step, per(f.step()))?;
    rec.gate(s, &f.gate)?;
    report(s, rec, &mut a, (x, y), terms, (&mut kx, &value))
}
