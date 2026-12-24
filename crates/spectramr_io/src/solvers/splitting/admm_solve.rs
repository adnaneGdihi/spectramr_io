//! The ADMM methods on Cartesian SENSE: their parameters and their run.

use super::super::methods::{Inputs, Record, Stat};
use super::super::params::{Default, Must, ParamSpec, Params, stop};
use super::super::space::per;
use super::admm::{Admm, Options};
use super::admm_data::DataSplit;
use super::shared::{Problem, buffers, problem, report};
use super::terms::Term;
use crate::core::error::Result;
use crate::sample::args::Ty;
use crate::solvers::Backend;

pub const STOP: &[ParamSpec] = &stop(100, 1e-3, 1e-6);
pub const STEPS: &[ParamSpec] = &[
    ParamSpec {
        name: "rho",
        ty: Ty::Number,
        default: Default::Number(0.1),
        must: Must::Above(0.0),
        doc: "The penalty of the split z = K x, relative to the bound of ||A||^2.",
    },
    ParamSpec {
        name: "cg_iter",
        ty: Ty::Int,
        default: Default::Int(5),
        must: Must::AtLeast(1.0),
        doc: "Warm-started CG steps of each x update.",
    },
];
/// What `tv_sense_admm` takes beyond split Bregman.
pub const VARIANTS: &[ParamSpec] = &[
    ParamSpec {
        name: "relaxation",
        ty: Ty::Number,
        default: Default::Number(1.0),
        must: Must::Above(0.0),
        doc: "Below 2. The over-relaxation of ADMM, which is the relaxation of the Douglas-Rachford \
              iteration on the dual problem; 1.5 to 1.8 often saves iterations.",
    },
    ParamSpec {
        name: "data_rho",
        ty: Ty::Maybe(&Ty::Number),
        default: Default::None,
        must: Must::Above(0.0),
        doc: "None keeps the data term in the x update. A value splits it too, z = A x with this \
              penalty: SDMM, at one A^H A more per iteration. At 1 the iterates are those of None.",
    },
];

/// Solves with the term `make(lam)` returns.
pub fn solve<S: Backend, T: Term<S>>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    x: &mut S::Vector,
    rec: &Record<S>,
    make: impl FnOnce(&S, S::Scalars) -> Result<T>,
) -> Result<()> {
    let y = i.y;
    let (relaxation, data_rho) = match p.declares("relaxation") {
        true => (p.number("relaxation")?, p.maybe("data_rho")?),
        false => (1.0, None),
    };
    let Problem { mut a, b, lam, my } = problem(s, i, p, x, rec, data_rho.is_some())?;
    let mut term = make(s, lam)?;
    let terms: &mut [&mut dyn Term<S>] = &mut [&mut term];
    let o = Options {
        rule: p.rule(S::HOST)?,
        rho: p.number("rho")?,
        cg_iter: p.count("cg_iter")?,
        relaxation,
    };
    let lip = rec.at(Stat::Lipschitz);
    let n = crate::solvers::ops::Operator::<S>::image_len(&a);
    let mut f = Admm::start(s, o, n, terms, lip, &b, x)?;
    if let (Some(r), Some(my)) = (data_rho, my) {
        f.split_data(DataSplit::new(s, r, &a, my, x)?);
    }
    f.prepare(s, &mut a, terms)?;
    let mut kx = buffers(s, terms)?;
    let value = s.scalars(0.0)?;
    f.advance(s, o.rule.max_iter, &mut a, terms, &b)?;
    s.copy(&f.x, x)?;
    rec.put(s, Stat::Rho, per(f.rho()))?;
    rec.gate(s, &f.gate)?;
    report(s, rec, &mut a, (x, y), terms, (&mut kx, &value))
}
