//! `argmin 1/2 ||A x - y||^2 + sum_k g_k(K_k x)` by Condat and Vu on the operator scaled to norm 1:
//! what the methods with differences over the frames share. Only `A^H A` is applied, so off the
//! grid the Toeplitz kernel serves every iteration.

use crate::core::error::Result;
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::methods::sparse::Start;
use crate::solvers::methods::{Record, Stat, absolute, rhs};
use crate::solvers::ops::{Operator, unit::Unit};
use crate::solvers::params::{Default, Must, ParamSpec, Params, stop};
use crate::solvers::space::{Norm, Op, per};
use crate::solvers::splitting::pdhg::{Constraint, Options, Pdhg};
use crate::solvers::splitting::shared::report;
use crate::solvers::splitting::terms::Term;

pub const STOP: &[ParamSpec] = &stop(300, 1e-3, 1e-6);
pub const SIGMA: ParamSpec = ParamSpec {
    name: "sigma",
    ty: Ty::Number,
    default: Default::Number(0.1),
    must: Must::Above(0.0),
    doc: "The dual step, for the operator scaled to norm 1; the primal one follows from it.",
};

pub const fn weight(name: &'static str, doc: &'static str) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Number,
        default: Default::Required,
        must: Must::AtLeast(0.0),
        doc,
    }
}

/// A term whose weight the solver gives it.
pub type Boxed<'t, S> = Box<dyn Term<S> + 't>;

/// Solves with the terms `make` returns for the weights named in `weights`, in that order.
pub fn solve<'t, S: Backend + 't, A: Operator<S>, const T: usize>(
    s: &S,
    mut a: A,
    c: Start<S::Vector>,
    p: &Params,
    (x, rec): (&mut S::Vector, &Record<S>),
    weights: [(&str, Stat); T],
    make: impl FnOnce([S::Scalars; T]) -> Result<Vec<Boxed<'t, S>>>,
) -> Result<()> {
    let mut b = s.vector(a.image_len())?;
    rhs(s, &mut a, c.y, &mut b)?;
    s.measure(Norm::Peak, c.plane, (0, 0), &b, rec.at(Stat::DataScale))?;
    rec.norm2(s, &mut a, None)?;
    match c.x_init {
        Some(v) => s.copy(v, x)?,
        None => s.zero(x)?,
    }
    // Divided by the bound of ||A||^2 the objective has the same minimiser.
    let mut a = Unit::new(s, a, rec.at(Stat::Lipschitz))?;
    s.scale(per(&a.inverse), &mut b)?;
    let mut scaled = Vec::with_capacity(T);
    for (name, stat) in weights {
        let lam = s.scalars(0.0)?;
        absolute(s, p.number(name)?, p, rec.at(Stat::DataScale), &lam)?;
        rec.put(s, stat, per(&lam))?;
        s.map(Op::Mul, per(&lam), per(&a.inverse), &lam)?;
        scaled.push(lam);
    }
    let scaled = scaled.try_into().map_err(|_| ()).expect("T weights");
    let mut own = make(scaled)?;
    let mut terms: Vec<&mut dyn Term<S>> = own.iter_mut().map(|t| &mut **t as _).collect();

    let one = s.scalars(1.0)?;
    let o = Options {
        rule: p.rule(S::HOST)?,
        sigma: p.number("sigma")?,
        gradient: true,
        constraint: Constraint::None,
    };
    let none = s.vector(0)?;
    let mut f = Pdhg::start(s, o, &mut a, &mut terms, &one, &b, none, x)?;
    let value = s.scalars(0.0)?;
    f.advance(s, o.rule.max_iter, &mut a, &mut terms)?;
    s.copy(&f.x, x)?;
    s.map(Op::Mul, per(f.step()), per(&a.inverse), rec.at(Stat::Step))?;
    rec.gate(s, &f.gate)?;
    let mut kx = f.into_buffers();
    report(s, rec, &mut a, (x, c.y), &mut terms, (&mut kx, &value))?;
    let j = rec.at(Stat::Objective);
    s.map(Op::Div, per(j), per(&a.inverse), j)
}
