//! Iteratively reweighted least squares (FOCUSS): `W = diag |c|^p` of the last coefficients
//! `c = F (x - x_ref)`, then the weighted system by conjugate gradients from the same `c`.
//!
//! A point that solves its own system is stationary for
//! `1/2 ||A x - y||^2 + lam / (2 - 2p) sum |c|^(2 - 2p)`, which for `p = 1/2` is `lam ||c||_1`;
//! the penalty of a step lies above it and touches it at the last iterate, so no step raises it.
//! A coefficient that is 0 stays 0, so no start may hold one ([`solve`]).
//!
//! The weights are of `|c| / D`, `D = max |A^H y|`, which only rescales `q` and `lam`.
//!
//! Test: the residual of the new system at the last iterate, relative to its right-hand side. It
//! is the first residual of the next step, so it costs no `A`.

use super::Ops;
use super::weighted::{Weighted, about};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::algo::cg::Cg;
use crate::solvers::algo::stop::{Gate, Rule};
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::lowrank::temporal::Frames;
use crate::solvers::methods::{Inputs, Record, Stat, rhs};
use crate::solvers::ops::{Operator, sense::Sense};
use crate::solvers::params::{Default, Must, ParamSpec, Params, SCALE, stop};
use crate::solvers::reg::Pair;
use crate::solvers::space::{Coef, Norm, Op, num, per};

pub const IRLS: Algorithm = Algorithm {
    name: "irls",
    takes: Takes::AnyPair,
};

/// `sum |c|^(2 - 2p)` of the coefficients `c` of `transform`, an L1 norm at `p = 1/2` only.
pub const fn powers(transform: &'static str) -> Pair {
    Pair {
        g: "power_2_minus_2p",
        transform,
        exact_prox: false,
        quadratic: false,
    }
}

pub const STOP: &[ParamSpec] = &{
    let mut s = stop(10, 1e-3, 1e-6);
    s[2].default = Default::Int(1);
    s
};
pub const WEIGHT: &[ParamSpec] = &[
    ParamSpec {
        name: "lam",
        ty: Ty::Number,
        default: Default::Required,
        must: Must::Above(0.0),
        doc: "The weight of the penalty lam / (2 - 2p) sum |c|^(2 - 2p), relative to \
              (max |A^H y|)^(2p). At p = 0.5 it is that of lam ||c||_1; the best value depends on \
              the data, try 0.001 to 0.05.",
    },
    SCALE,
    ParamSpec {
        name: "p",
        ty: Ty::Number,
        default: Default::Number(0.5),
        must: Must::Above(0.0),
        doc: "The power of the weights |c|^p, below 1. 0.5 is an L1 norm; above it the penalty is \
              not convex.",
    },
    ParamSpec {
        name: "cg_iter",
        ty: Ty::Int,
        default: Default::Int(10),
        must: Must::AtLeast(1.0),
        doc: "Conjugate gradient steps for each set of weights; max_iter counts the sets.",
    },
];

pub fn power(method: &str, p: &Params) -> Result<()> {
    let v = p.number("p")?;
    if v >= 1.0 {
        return Err(Error::Value(format!(
            "{method}: p must be below 1, got {v}"
        )));
    }
    Ok(())
}

/// A coefficient of the start counts as 0 up to this times the largest pixel of `x_init`, `x_ref`
/// and `A^H y`.
const ROUNDING: f64 = 1e-6;

/// From `x_init`, or `x_ref + A^H (y - A x_ref)`, one gradient step from `x_ref`. The step also
/// gives the coefficients that are 0 in `x_init - x_ref`: their weights would be 0 and hold them.
pub fn solve<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    x: &mut S::Vector,
    rec: &Record<S>,
    f: Option<Frames<S>>,
) -> Result<()> {
    let plane = (i.coils.grid.h, i.coils.grid.w);
    let mut a = Sense::new(s, i.coils, i.maps, i.mask)?;
    let n = a.image_len();
    let mut b = s.vector(n)?;
    rhs(s, &mut a, i.y, &mut b)?;
    let (scale, unit) = (rec.at(Stat::DataScale), s.scalars(0.0)?);
    s.measure(Norm::Peak, plane, (0, 0), &b, scale)?;
    let (power, lam) = (p.number("p")?, s.scalars(p.number("lam")?)?);
    s.map(Op::Pow, per(scale), num(2.0 * power), &unit)?;
    if p.text("lambda_scale")? == "absolute" {
        s.map(Op::Div, per(&lam), per(&unit), &lam)?;
    }
    s.map(Op::Mul, per(&lam), per(&unit), rec.at(Stat::Lam))?;
    about(s, &mut a, i.x_ref, x, &mut b)?;
    match i.x_init {
        Some(v) => {
            s.copy(v, x)?;
            if let Some(r) = i.x_ref {
                s.axpby(num(-1.0), r, num(1.0), x)?;
            }
        }
        None => s.copy(&b, x)?,
    }
    let mut m = Weighted::new(s, a, f, lam)?;
    let (mut c, mut old, mut q) = (s.vector(n)?, s.vector(n)?, s.vector(n)?);
    let (mut fb, mut r) = (s.vector(n)?, s.vector(n)?);
    m.analyse(s, x, &mut c)?;
    m.analyse(s, &b, &mut fb)?;
    if let Some(v) = i.x_init {
        // What of c is 0 but for rounding, which is relative to the images it is the difference of.
        let (limit, peak) = (s.scalars(0.0)?, s.scalars(0.0)?);
        s.map(Op::Add, per(scale), num(0.0), &limit)?;
        for v in [Some(v), i.x_ref].into_iter().flatten() {
            s.measure(Norm::Peak, plane, (0, 0), v, &peak)?;
            s.map(Op::Max, per(&limit), per(&peak), &limit)?;
        }
        s.map(Op::Mul, per(&limit), num(ROUNDING), &limit)?;
        s.seed(&limit, &fb, &mut c)?;
    }

    let inner = Rule {
        max_iter: p.count("cg_iter")?,
        tol: 0.0,
        check_every: 1,
        early_exit: false,
    };
    let rule = p.rule(S::HOST)?;
    let mut gate = Gate::new(s, rule)?;
    let mut normal = |s: &S, v: &S::Vector, o: &mut S::Vector| m.normal(s, v, o);
    // The buffers only: from zero it applies nothing.
    let mut cg = Cg::start(s, n, inner, &mut normal, &fb, (&q, true))?;
    let mut reweigh =
        |s: &S, m: &mut Weighted<S>, cg: &mut Cg<S>, c: &S::Vector, q: &mut S::Vector| {
            s.power_weights(power, scale, c, &mut m.w, q)?;
            m.weigh(s, &fb, &mut r)?;
            cg.restart(s, &mut |s, v, o| m.normal(s, v, o), &r, (q, false))
        };
    let stationary = |cg: &Cg<S>, s: &S, g: &Gate<S>| {
        s.map(Op::Add, per(&cg.gate.reference2), num(0.0), &g.reference2)?;
        s.map(Op::Add, per(&cg.gate.size2), num(0.0), &g.size2)
    };
    reweigh(s, &mut m, &mut cg, &c, &mut q)?;
    loop {
        cg.advance(s, inner.max_iter, &mut |s, v, o| m.normal(s, v, o), &mut q)?;
        std::mem::swap(&mut c, &mut old);
        m.weigh(s, &q, &mut c)?;
        s.hold(&gate.active, &old, &mut c)?;
        reweigh(s, &mut m, &mut cg, &c, &mut q)?;
        if !gate.round(s, |s, g| stationary(&cg, s, g))? {
            break;
        }
    }
    gate.judge(s, |s, g| stationary(&cg, s, g))?;
    rec.gate(s, &gate)?;
    m.synthesise(s, &c, x)?;
    if let Some(r) = i.x_ref {
        s.axpby(num(1.0), r, num(1.0), x)?;
    }
    rec.objective(s, &mut m.a, (x, i.y), None)?;
    // With q = c / w the penalty is lam / (2 - 2p) ||q||^2 in the weight of the system.
    let (j, extra) = (rec.at(Stat::Objective), s.scalars(0.0)?);
    s.dot(&q, &q, &extra)?;
    let half = Coef {
        k: 0.5 / (1.0 - power),
        s: Some(&m.lam),
    };
    s.map(Op::Mul, per(&extra), half, &extra)?;
    s.map(Op::Add, per(j), per(&extra), j)
}
